# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: embedsignature=True

"""
Fast (nogil + OpenMP) implementation of MultiplicativeMixnetBatch.

The Python implementation decrypts and re-randomizes every ciphertext pair in
pure Python/GMPY2, which is CPU-bound and GIL-bound. This extension mirrors the
same math but performs the heavy powmod/mul operations in C with GMP and runs
the per-ciphertext loop in parallel using OpenMP.

Signature exposed to Python:

    multiplicative_mixnet_batch(batch_pairs, p, inverse, seed=1, num_threads=4)

Args:
    batch_pairs : list of pairs, each pair is [oneEncoding, zeroEncoding]
                  where each encoding is a list of [c1, c2] (gmpy2.mpz).
    p           : modulus (gmpy2.mpz)
    inverse     : ElGamal secret exponent inverse (gmpy2.mpz) used for decrypt
    seed        : random seed for per-thread RNG (default: 1)
    num_threads : OpenMP thread count

Returns:
    Same structure as input, but with each ciphertext decrypted and
    re-encrypted by a random exponent sk_2.
"""

from cpython.ref cimport PyObject
from libc.stdlib cimport malloc, free
from libc.stdint cimport uint64_t
from libc.stddef cimport size_t
from libc.string cimport memcpy
cimport cython

cdef extern from "gmp.h":
    ctypedef struct __mpz_struct:
        pass
    ctypedef __mpz_struct mpz_t[1]
    ctypedef __mpz_struct *mpz_ptr
    ctypedef const __mpz_struct *mpz_srcptr

    void mpz_init(mpz_t x) nogil
    void mpz_clear(mpz_t x) nogil
    void mpz_set(mpz_t rop, mpz_srcptr op) nogil
    void mpz_powm(mpz_t rop, mpz_srcptr base, mpz_srcptr exp, mpz_srcptr mod) nogil
    void mpz_mul(mpz_t rop, mpz_srcptr op1, mpz_srcptr op2) nogil
    void mpz_fdiv_r(mpz_t r, mpz_srcptr n, mpz_srcptr d) nogil
    void mpz_add_ui(mpz_t rop, mpz_srcptr op1, unsigned long int op2) nogil
    size_t mpz_sizeinbase(mpz_srcptr op, int base) nogil
    char* mpz_get_str(char *str, int base, mpz_srcptr op) nogil
    void* mpz_export(void *rop, size_t *countp, int order, size_t size,
                     int endian, size_t nails, mpz_srcptr op) nogil
    void mpz_import(mpz_t rop, size_t count, int order, size_t size,
                    int endian, size_t nails, const void *op) nogil

    ctypedef struct __gmp_randstate_struct:
        pass
    ctypedef __gmp_randstate_struct gmp_randstate_t[1]
    void gmp_randinit_default(gmp_randstate_t state) nogil
    void gmp_randseed_ui(gmp_randstate_t state, unsigned long int seed) nogil
    void mpz_urandomm(mpz_t rop, gmp_randstate_t state, mpz_srcptr n) nogil
    void gmp_randclear(gmp_randstate_t state) nogil

cdef extern from "omp.h":
    int omp_get_thread_num() nogil
    int omp_get_max_threads() nogil
    void omp_set_num_threads(int num_threads) nogil

from cython.parallel cimport prange

cdef extern from "gmpy2.h":
    ctypedef struct MPZ_Object:
        mpz_t z

# Helper: get mpz_t pointer from gmpy2.mpz
cdef inline mpz_ptr get_mpz_ptr(obj):
    return (<MPZ_Object*> <PyObject*> obj).z


cdef inline object mpz_to_py(mpz_t v):
    """Convert mpz_t to gmpy2.mpz via hex string (much faster than decimal for large numbers)."""
    import gmpy2
    cdef char* s = mpz_get_str(NULL, 16, v)
    if s == NULL:
        raise MemoryError("mpz_get_str failed")
    try:
        py_s = s.decode('ascii')
        return gmpy2.mpz(py_s, 16)
    finally:
        free(s)


cdef struct PairInfo:
    int pair_idx
    int enc_type   # 0=oneEncoding, 1=zeroEncoding
    int offset     # position inside encoding list


@cython.boundscheck(False)
@cython.wraparound(False)
def multiplicative_mixnet_batch(batch_pairs, p, inverse, unsigned int seed=1, int num_threads=4):
    """Cython+OpenMP accelerated MultiplicativeMixnetBatch."""
    import gmpy2

    if batch_pairs is None or len(batch_pairs) == 0:
        return []

    cdef int total_pairs = 0
    cdef int pair_idx, i, enc_len
    cdef int tid
    cdef int num_pairs
    cdef int threads
    cdef int sk_idx

    # Count total ciphertexts (both oneEncoding and zeroEncoding)
    for pair in batch_pairs:
        total_pairs += len(pair[0])
        total_pairs += len(pair[1])

    if total_pairs == 0:
        return [[] for _ in range(len(batch_pairs))]

    threads = num_threads
    if threads <= 0:
        threads = omp_get_max_threads()
    threads = min(threads, total_pairs)

    # Allocate flat arrays
    cdef mpz_t* c1_in = <mpz_t*> malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_in = <mpz_t*> malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c1_out = <mpz_t*> malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_out = <mpz_t*> malloc(total_pairs * sizeof(mpz_t))
    cdef PairInfo* info = <PairInfo*> malloc(total_pairs * sizeof(PairInfo))
    if not (c1_in and c2_in and c1_out and c2_out and info):
        raise MemoryError("Allocation failed")

    cdef mpz_t p_c, inv_c
    cdef gmp_randstate_t pair_state
    cdef mpz_t* sk_pair
    cdef mpz_t* dec_array
    mpz_init(p_c); mpz_set(p_c, get_mpz_ptr(p))
    mpz_init(inv_c); mpz_set(inv_c, get_mpz_ptr(inverse))

    cdef int idx = 0
    cdef object enc
    # Pack
    try:
        for pair_idx, pair in enumerate(batch_pairs):
            # lhs.OneEncoding
            for i, enc in enumerate(pair[0]):
                mpz_init(c1_in[idx]); mpz_set(c1_in[idx], get_mpz_ptr(enc[0]))
                mpz_init(c2_in[idx]); mpz_set(c2_in[idx], get_mpz_ptr(enc[1]))
                mpz_init(c1_out[idx]); mpz_init(c2_out[idx])
                info[idx].pair_idx = pair_idx
                info[idx].enc_type = 0
                info[idx].offset = i
                idx += 1
            # rhs.ZeroEncoding
            for i, enc in enumerate(pair[1]):
                mpz_init(c1_in[idx]); mpz_set(c1_in[idx], get_mpz_ptr(enc[0]))
                mpz_init(c2_in[idx]); mpz_set(c2_in[idx], get_mpz_ptr(enc[1]))
                mpz_init(c1_out[idx]); mpz_init(c2_out[idx])
                info[idx].pair_idx = pair_idx
                info[idx].enc_type = 1
                info[idx].offset = i
                idx += 1

        # Draw one re-encryption exponent per pair.
        # This preserves MM semantics: all ciphertexts in the same pair share sk_2.
        num_pairs = len(batch_pairs)
        sk_pair = <mpz_t*> malloc(num_pairs * sizeof(mpz_t))
        if not sk_pair:
            raise MemoryError("sk pair alloc failed")

        gmp_randinit_default(pair_state)
        gmp_randseed_ui(pair_state, seed + 1)
        for pair_idx in range(num_pairs):
            mpz_init(sk_pair[pair_idx])
            mpz_urandomm(sk_pair[pair_idx], pair_state, p_c)
            mpz_add_ui(sk_pair[pair_idx], sk_pair[pair_idx], 1)
        gmp_randclear(pair_state)

        # Parallel compute (per-thread scratch mpz)
        omp_set_num_threads(threads)
        dec_array = <mpz_t*> malloc(threads * sizeof(mpz_t))
        if not dec_array:
            raise MemoryError("rng alloc failed")
        for i in range(threads):
            mpz_init(dec_array[i])

        # Each iteration independent (nogil, OpenMP)
        with nogil:
            for i in prange(total_pairs, schedule='static'):
                tid = omp_get_thread_num()

                # Use the same sk for all messages in the same pair.
                sk_idx = info[i].pair_idx

                # decrypt: dec = c2_in * c1_in^{inverse} mod p
                mpz_powm(dec_array[tid], c1_in[i], inv_c, p_c)
                mpz_mul(dec_array[tid], dec_array[tid], c2_in[i])
                mpz_fdiv_r(dec_array[tid], dec_array[tid], p_c)

                # re-encrypt
                mpz_powm(c1_out[i], c1_in[i], sk_pair[sk_idx], p_c)
                mpz_powm(c2_out[i], dec_array[tid], sk_pair[sk_idx], p_c)

        # Clean temporaries
        for i in range(threads):
            mpz_clear(dec_array[i])
        free(dec_array)
        for pair_idx in range(num_pairs):
            mpz_clear(sk_pair[pair_idx])
        free(sk_pair)

        # Unpack to Python structure
        result = [None] * num_pairs
        for pair_idx in range(num_pairs):
            # Pre-size lists
            lhs_one_len = len(batch_pairs[pair_idx][0])
            rhs_zero_len = len(batch_pairs[pair_idx][1])
            result[pair_idx] = [[None] * lhs_one_len, [None] * rhs_zero_len]

        for i in range(total_pairs):
            py_c1 = mpz_to_py(c1_out[i])
            py_c2 = mpz_to_py(c2_out[i])
            dest = result[info[i].pair_idx][info[i].enc_type]
            dest[info[i].offset] = [py_c1, py_c2]

        return result

    finally:
        # Free mpz_t arrays
        for i in range(total_pairs):
            if c1_in != NULL:
                mpz_clear(c1_in[i])
            if c2_in != NULL:
                mpz_clear(c2_in[i])
            if c1_out != NULL:
                mpz_clear(c1_out[i])
            if c2_out != NULL:
                mpz_clear(c2_out[i])
        if c1_in: free(c1_in)
        if c2_in: free(c2_in)
        if c1_out: free(c1_out)
        if c2_out: free(c2_out)
        if info: free(info)
        mpz_clear(p_c)
        mpz_clear(inv_c)
