# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: embedsignature=True

"""
Fast Cython+GMP+OpenMP implementation of RefreshMixnet.

Achieves true multi-core parallelism by:
1. Using GMP mpz_powm directly (bypassing Python overhead)
2. Using OpenMP prange with nogil (bypassing GIL)
3. Using flattened data structure for better load balancing

Performance: Expected ~linear speedup with thread count.
"""

from cpython.ref cimport PyObject
from libc.stdlib cimport malloc, free, realloc
from libc.stdint cimport uint64_t
from libc.string cimport strlen
from libc.stddef cimport size_t
cimport cython

# Import GMP functions
cdef extern from "gmp.h":
    ctypedef struct __mpz_struct:
        pass
    ctypedef __mpz_struct mpz_t[1]
    ctypedef __mpz_struct *mpz_ptr
    ctypedef const __mpz_struct *mpz_srcptr
    
    # GMP arithmetic functions
    void mpz_init(mpz_t x) nogil
    void mpz_clear(mpz_t x) nogil
    void mpz_set(mpz_t rop, mpz_srcptr op) nogil
    void mpz_powm(mpz_t rop, mpz_srcptr base, mpz_srcptr exp, mpz_srcptr mod) nogil
    void mpz_mul(mpz_t rop, mpz_srcptr op1, mpz_srcptr op2) nogil
    void mpz_fdiv_r(mpz_t r, mpz_srcptr n, mpz_srcptr d) nogil
    
    # GMP random functions
    ctypedef struct __gmp_randstate_struct:
        pass
    ctypedef __gmp_randstate_struct gmp_randstate_t[1]
    
    void gmp_randinit_default(gmp_randstate_t state) nogil
    void gmp_randseed_ui(gmp_randstate_t state, unsigned long int seed) nogil
    void mpz_urandomm(mpz_t rop, gmp_randstate_t state, mpz_srcptr n) nogil
    void gmp_randclear(gmp_randstate_t state) nogil
    void mpz_add_ui(mpz_t rop, mpz_srcptr op1, unsigned long int op2) nogil
    void mpz_sub_ui(mpz_t rop, mpz_srcptr op1, unsigned long int op2) nogil
    void mpz_invert(mpz_t rop, mpz_srcptr op, mpz_srcptr mod) nogil

# OpenMP functions
cdef extern from "omp.h":
    int omp_get_thread_num() nogil
    int omp_get_max_threads() nogil
    void omp_set_num_threads(int num_threads) nogil

# Cython parallel support
from cython.parallel cimport prange

# Import gmpy2 C API
cdef extern from "gmpy2.h":
    # MPZ_Object structure
    ctypedef struct MPZ_Object:
        mpz_t z
    
    # Macro to access mpz_t from Python object
    # #define MPZ(obj)  (((MPZ_Object*)(obj))->z)
    
    # C API functions
    ctypedef struct CTXT_Object:
        pass
    
    MPZ_Object* GMPy_MPZ_New(CTXT_Object *context)
    
    # We'll use a simple wrapper for the MPZ macro
    inline mpz_ptr MPZ_PTR(PyObject* obj):
        return (<MPZ_Object*>obj).z

# Helper to get mpz_t pointer from gmpy2.mpz Python object
cdef inline mpz_ptr get_mpz_ptr(obj):
    """Extract mpz_t pointer from gmpy2.mpz object using gmpy2 C API"""
    return (<MPZ_Object*><PyObject*>obj).z

# We need additional GMP functions
cdef extern from "gmp.h":
    char* mpz_get_str(char *str, int base, mpz_srcptr op) nogil
    void mpz_import(mpz_t rop, size_t count, int order, size_t size, int endian, size_t nails, const void *op) nogil
    void* mpz_export(void *rop, size_t *countp, int order, size_t size, int endian, size_t nails, mpz_srcptr op) nogil
    size_t mpz_sizeinbase(mpz_srcptr op, int base) nogil

# Helper to create gmpy2.mpz from mpz_t
cdef object create_gmpy2_mpz_from_str(mpz_t value):
    """Create a new gmpy2.mpz object from an mpz_t value via string conversion"""
    import gmpy2
    
    # Get string representation
    cdef char* str_ptr = mpz_get_str(NULL, 10, value)
    if str_ptr == NULL:
        raise MemoryError("Failed to convert mpz to string")
    
    try:
        # Convert to Python string then to gmpy2.mpz
        py_str = str_ptr.decode('ascii')
        result = gmpy2.mpz(py_str)
        return result
    finally:
        free(str_ptr)

# Structure to track pair locations for unpacking
cdef struct PairInfo:
    int entry_idx
    int pair_type  # 0=ID, 1=ZeroEncoding, 2=OneEncoding
    int offset  # Index within encoding list (0 for ID)

def refresh_entries_inplace(entries, p, g, k_all, seed, num_threads=4):
    """
    Refresh entries in-place using GMP+OpenMP for true multi-core parallelism.
    
    This implements the "pack → nogil compute → unpack" pattern:
    1. Pack: Extract all (c1, c2) pairs into flat C arrays
    2. Compute (nogil): Use OpenMP to parallelize powmod operations
    3. Unpack: Create new gmpy2.mpz objects and write back to entries
    
    Args:
        entries: List of EntryStorage objects
        p: Prime modulus (gmpy2.mpz)
        g: Generator (gmpy2.mpz)
        k_all: Aggregated public key (gmpy2.mpz)
        seed: Random seed (int)
        num_threads: Number of OpenMP threads to use
        
    Returns:
        None (modifies entries in-place)
    """
    import gmpy2
    
    if not entries:
        return
    
    # === PHASE 1: Pack - Extract all pairs (with GIL) ===
    cdef int num_entries = len(entries)
    cdef int total_pairs = 0
    
    # Count total pairs
    for entry in entries:
        total_pairs += 1  # ID
        total_pairs += len(entry.ZeroEncoding)
        total_pairs += len(entry.OneEncoding)
    
    if total_pairs == 0:
        return
    
    # Allocate flat arrays for input/output
    cdef mpz_t* c1_in = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_in = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c1_out = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_out = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef PairInfo* pair_info = <PairInfo*>malloc(total_pairs * sizeof(PairInfo))
    
    if not (c1_in and c2_in and c1_out and c2_out and pair_info):
        raise MemoryError("Failed to allocate memory for pairs")
    
    # Declare ALL variables at function scope (before try block)
    # Note: Don't declare 'entry' as it's used in for-loops and will be inferred
    cdef int i, j, pair_idx = 0
    cdef int tid, actual_threads, entry_idx, pair_type, offset
    cdef uint64_t thread_seed
    cdef mpz_t p_c, g_c, k_all_c, p_minus_one
    cdef gmp_randstate_t* rs_array
    cdef mpz_t* s_array
    cdef mpz_t* gs_array
    cdef mpz_t* ks_array
    cdef mpz_t* tmp_array
    cdef object new_c1, new_c2
    
    try:
        # Initialize all mpz_t values
        for i in range(total_pairs):
            mpz_init(c1_in[i])
            mpz_init(c2_in[i])
            mpz_init(c1_out[i])
            mpz_init(c2_out[i])
        
        # Pack all pairs into flat arrays
        pair_idx = 0
        for i, entry in enumerate(entries):
            # ID
            mpz_set(c1_in[pair_idx], get_mpz_ptr(entry.ID[0]))
            mpz_set(c2_in[pair_idx], get_mpz_ptr(entry.ID[1]))
            pair_info[pair_idx].entry_idx = i
            pair_info[pair_idx].pair_type = 0
            pair_info[pair_idx].offset = 0
            pair_idx += 1
            
            # ZeroEncoding
            for j, pair in enumerate(entry.ZeroEncoding):
                mpz_set(c1_in[pair_idx], get_mpz_ptr(pair[0]))
                mpz_set(c2_in[pair_idx], get_mpz_ptr(pair[1]))
                pair_info[pair_idx].entry_idx = i
                pair_info[pair_idx].pair_type = 1
                pair_info[pair_idx].offset = j
                pair_idx += 1
            
            # OneEncoding
            for j, pair in enumerate(entry.OneEncoding):
                mpz_set(c1_in[pair_idx], get_mpz_ptr(pair[0]))
                mpz_set(c2_in[pair_idx], get_mpz_ptr(pair[1]))
                pair_info[pair_idx].entry_idx = i
                pair_info[pair_idx].pair_type = 2
                pair_info[pair_idx].offset = j
                pair_idx += 1
        
        # === PHASE 2: Compute (nogil) - Parallel refresh with OpenMP ===
        mpz_init(p_c)
        mpz_init(g_c)
        mpz_init(k_all_c)
        mpz_init(p_minus_one)
        
        # Copy Python objects to C
        mpz_set(p_c, get_mpz_ptr(p))
        mpz_set(g_c, get_mpz_ptr(g))
        mpz_set(k_all_c, get_mpz_ptr(k_all))
        mpz_sub_ui(p_minus_one, p_c, 1)
        
        # Set number of threads BEFORE allocating arrays!
        actual_threads = min(num_threads, total_pairs)
        if actual_threads <= 0:
            actual_threads = 1
        omp_set_num_threads(actual_threads)
        
        # Parallel loop (nogil)
        # Allocate per-thread temporary variables
        rs_array = <gmp_randstate_t*>malloc(actual_threads * sizeof(gmp_randstate_t))
        s_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        gs_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        ks_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        tmp_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        
        if not (rs_array and s_array and gs_array and ks_array and tmp_array):
            raise MemoryError("Failed to allocate thread-local arrays")
        
        # Initialize per-thread variables
        for tid in range(actual_threads):
            gmp_randinit_default(rs_array[tid])
            gmp_randseed_ui(rs_array[tid], <uint64_t>seed + <uint64_t>tid)
            mpz_init(s_array[tid])
            mpz_init(gs_array[tid])
            mpz_init(ks_array[tid])
            mpz_init(tmp_array[tid])
        
        with nogil:
            # OpenMP parallel for (prange enables automatic parallelization)
            for i in prange(total_pairs, schedule='dynamic'):
                # Get thread ID and use thread-local variables
                tid = omp_get_thread_num()
                
                # Generate random s in [1, p-1] (unique per pair)
                mpz_urandomm(s_array[tid], rs_array[tid], p_minus_one)
                mpz_add_ui(s_array[tid], s_array[tid], 1)
                
                # Compute g^s mod p
                mpz_powm(gs_array[tid], g_c, s_array[tid], p_c)
                
                # Compute k_all^s mod p
                mpz_powm(ks_array[tid], k_all_c, s_array[tid], p_c)
                
                # c1_out = (c1_in * gs) mod p
                mpz_mul(tmp_array[tid], c1_in[i], gs_array[tid])
                mpz_fdiv_r(c1_out[i], tmp_array[tid], p_c)
                
                # c2_out = (c2_in * ks) mod p
                mpz_mul(tmp_array[tid], c2_in[i], ks_array[tid])
                mpz_fdiv_r(c2_out[i], tmp_array[tid], p_c)
        
        # Cleanup thread-local arrays
        for tid in range(actual_threads):
            gmp_randclear(rs_array[tid])
            mpz_clear(s_array[tid])
            mpz_clear(gs_array[tid])
            mpz_clear(ks_array[tid])
            mpz_clear(tmp_array[tid])
        
        free(rs_array)
        free(s_array)
        free(gs_array)
        free(ks_array)
        free(tmp_array)
        
        # Cleanup modulus copies
        mpz_clear(p_c)
        mpz_clear(g_c)
        mpz_clear(k_all_c)
        mpz_clear(p_minus_one)
        
        # === PHASE 3: Unpack - Write results back to Python objects (with GIL) ===
        for i in range(total_pairs):
            entry_idx = pair_info[i].entry_idx
            pair_type = pair_info[i].pair_type
            offset = pair_info[i].offset
            entry = entries[entry_idx]
            
            # Create new gmpy2.mpz objects
            new_c1 = create_gmpy2_mpz_from_str(c1_out[i])
            new_c2 = create_gmpy2_mpz_from_str(c2_out[i])
            
            # Write back to appropriate location
            if pair_type == 0:  # ID
                entry.ID = [new_c1, new_c2]
            elif pair_type == 1:  # ZeroEncoding
                entry.ZeroEncoding[offset] = [new_c1, new_c2]
            elif pair_type == 2:  # OneEncoding
                entry.OneEncoding[offset] = [new_c1, new_c2]
        
        # Cleanup
        for i in range(total_pairs):
            mpz_clear(c1_in[i])
            mpz_clear(c2_in[i])
            mpz_clear(c1_out[i])
            mpz_clear(c2_out[i])
    
    finally:
        # Free allocated memory
        free(c1_in)
        free(c2_in)
        free(c1_out)
        free(c2_out)
        free(pair_info)


# ============================================================================
# MultiplicativeMixnet Fast Implementation
# ============================================================================

# Structure to track message locations for unpacking
cdef struct MessageInfo:
    int pair_idx      # Index of pair
    int encoding_idx  # 0=oneEncoding, 1=zeroEncoding
    int msg_idx       # Index within encoding

def multiplicative_mixnet_batch_fast(batch_pairs, p, x_inv, sk_2, num_threads=4):
    """
    Fast MultiplicativeMixnet implementation using GMP+OpenMP.
    
    This implements decrypt + re-encrypt (powmod) for MMB phase:
    1. Decrypt: msg_tmp = (gr^(-x) * m) mod p
    2. Re-encrypt: gr_out = gr^sk_2 mod p, m_out = msg_tmp^sk_2 mod p
    
    Args:
        batch_pairs: List of pairs, each pair is [[oneEncoding], [zeroEncoding]]
                     Each encoding is a list of [c1, c2] pairs (gmpy2.mpz)
        p: Prime modulus (gmpy2.mpz)
        x_inv: Inverse exponent for decryption = (p - x - 1) (gmpy2.mpz)
        sk_2: Re-encryption exponent (gmpy2.mpz)
        num_threads: Number of OpenMP threads
        
    Returns:
        List of processed pairs with same structure as input
    """
    import gmpy2
    
    if not batch_pairs:
        return []
    
    # === PHASE 1: Pack - Flatten all messages ===
    cdef int num_pairs = len(batch_pairs)
    cdef int total_messages = 0
    
    # Count total messages
    for pair in batch_pairs:
        for encoding in pair:
            total_messages += len(encoding)
    
    if total_messages == 0:
        return batch_pairs
    
    # Allocate flat arrays
    cdef mpz_t* gr_in = <mpz_t*>malloc(total_messages * sizeof(mpz_t))
    cdef mpz_t* m_in = <mpz_t*>malloc(total_messages * sizeof(mpz_t))
    cdef mpz_t* gr_out = <mpz_t*>malloc(total_messages * sizeof(mpz_t))
    cdef mpz_t* m_out = <mpz_t*>malloc(total_messages * sizeof(mpz_t))
    cdef MessageInfo* msg_info = <MessageInfo*>malloc(total_messages * sizeof(MessageInfo))
    
    if not (gr_in and m_in and gr_out and m_out and msg_info):
        raise MemoryError("Failed to allocate memory for MMB messages")
    
    # Declare variables at function scope
    cdef int i, j, k, msg_idx = 0
    cdef int tid, actual_threads, loop_idx
    cdef mpz_t p_c, x_inv_c, sk_2_c
    cdef mpz_t* tmp_array
    cdef mpz_t* gr_inv_array
    cdef object new_gr, new_m
    
    try:
        # Initialize all mpz_t values
        for i in range(total_messages):
            mpz_init(gr_in[i])
            mpz_init(m_in[i])
            mpz_init(gr_out[i])
            mpz_init(m_out[i])
        
        # Pack all messages into flat arrays
        msg_idx = 0
        for i, pair in enumerate(batch_pairs):
            for j, encoding in enumerate(pair):
                for k, msg in enumerate(encoding):
                    mpz_set(gr_in[msg_idx], get_mpz_ptr(msg[0]))
                    mpz_set(m_in[msg_idx], get_mpz_ptr(msg[1]))
                    msg_info[msg_idx].pair_idx = i
                    msg_info[msg_idx].encoding_idx = j
                    msg_info[msg_idx].msg_idx = k
                    msg_idx += 1
        
        # === PHASE 2: Compute (nogil) - Parallel decrypt + re-encrypt ===
        mpz_init(p_c)
        mpz_init(x_inv_c)
        mpz_init(sk_2_c)
        
        # Copy Python objects to C
        mpz_set(p_c, get_mpz_ptr(p))
        mpz_set(x_inv_c, get_mpz_ptr(x_inv))
        mpz_set(sk_2_c, get_mpz_ptr(sk_2))
        
        # Set number of threads
        actual_threads = min(num_threads, total_messages)
        if actual_threads <= 0:
            actual_threads = 1
        omp_set_num_threads(actual_threads)
        
        # Allocate per-thread temporary variables
        tmp_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        gr_inv_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        
        if not (tmp_array and gr_inv_array):
            raise MemoryError("Failed to allocate thread-local arrays for MMB")
        
        # Initialize per-thread variables
        for tid in range(actual_threads):
            mpz_init(tmp_array[tid])
            mpz_init(gr_inv_array[tid])
        
        with nogil:
            # OpenMP parallel for
            for loop_idx in prange(total_messages, schedule='dynamic'):
                tid = omp_get_thread_num()
                
                # Step 1: Decrypt
                # gr_inv = gr^(x_inv) mod p = gr^(p-x-1) mod p
                mpz_powm(gr_inv_array[tid], gr_in[loop_idx], x_inv_c, p_c)
                
                # msg_tmp = (gr_inv * m) mod p
                mpz_mul(tmp_array[tid], gr_inv_array[tid], m_in[loop_idx])
                mpz_fdiv_r(tmp_array[tid], tmp_array[tid], p_c)
                
                # Step 2: Re-encrypt
                # gr_out = gr^sk_2 mod p
                mpz_powm(gr_out[loop_idx], gr_in[loop_idx], sk_2_c, p_c)
                
                # m_out = msg_tmp^sk_2 mod p
                mpz_powm(m_out[loop_idx], tmp_array[tid], sk_2_c, p_c)
        
        # Cleanup thread-local arrays
        for tid in range(actual_threads):
            mpz_clear(tmp_array[tid])
            mpz_clear(gr_inv_array[tid])
        
        free(tmp_array)
        free(gr_inv_array)
        
        # Cleanup modulus copies
        mpz_clear(p_c)
        mpz_clear(x_inv_c)
        mpz_clear(sk_2_c)
        
        # === PHASE 3: Unpack - Write results back ===
        # Create output structure matching input
        output_batch = []
        for pair in batch_pairs:
            output_pair = []
            for encoding in pair:
                output_encoding = []
                for _ in encoding:
                    output_encoding.append(None)
                output_pair.append(output_encoding)
            output_batch.append(output_pair)
        
        # Fill in the results
        for i in range(total_messages):
            pair_idx = msg_info[i].pair_idx
            encoding_idx = msg_info[i].encoding_idx
            msg_idx = msg_info[i].msg_idx
            
            # Create new gmpy2.mpz objects
            new_gr = create_gmpy2_mpz_from_str(gr_out[i])
            new_m = create_gmpy2_mpz_from_str(m_out[i])
            
            # Write to output structure
            output_batch[pair_idx][encoding_idx][msg_idx] = [new_gr, new_m]
        
        # Cleanup
        for i in range(total_messages):
            mpz_clear(gr_in[i])
            mpz_clear(m_in[i])
            mpz_clear(gr_out[i])
            mpz_clear(m_out[i])
    
    finally:
        # Free allocated memory
        free(gr_in)
        free(m_in)
        free(gr_out)
        free(m_out)
        free(msg_info)
    
    return output_batch


# ============================================================================
# Offline Re-randomization Mask Pool
# ============================================================================
#
# RefreshMixnet's hot path is two fixed-base modular exponentiations per pair:
#     c1_out = c1_in * g^s   mod p
#     c2_out = c2_in * k_all^s mod p
# where s is a FRESH random exponent and (g, k_all, p) are constants bound to
# the worker's key material. Those powmods are data-independent: they only
# depend on s and on the worker's key, both of which can be drawn offline.
#
# The mask pool precomputes batches of (g^s_i, k_all^s_i) pairs in parallel
# using the same OpenMP + GMP infrastructure, then caches them as gmpy2.mpz
# lists. At refresh time we replace `pow(g, s, p)` and `pow(k_all, s, p)` with
# two list lookups plus one modular multiplication each — O(M(p)) instead of
# O(M(p) * log p). On our 1024-bit prime this turns refresh from ~4s down to
# a few hundred milliseconds.
#
# Each worker MUST precompute its own pool (private s values); reusing a mask
# across workers would let observers cross-link ciphertexts.

def precompute_mask_pool(p, g, k_all, int n, seed, num_threads=4):
    """
    Offline precompute n rerandomization masks (g^s_i, k_all^s_i) mod p.

    Args:
        p: Prime modulus (gmpy2.mpz)
        g: Generator (gmpy2.mpz)
        k_all: Aggregated public key (gmpy2.mpz)
        n: Number of masks to generate (must be > 0)
        seed: Random seed (int) — each thread uses seed+tid, so callers
              should pass a fresh cryptographic seed per pool refill.
        num_threads: OpenMP thread count.

    Returns:
        (c1_masks, c2_masks): two Python lists of gmpy2.mpz, each of length n.
            c1_masks[i] = g^s_i mod p
            c2_masks[i] = k_all^s_i mod p
    """
    import gmpy2

    if n <= 0:
        return [], []

    cdef int i, tid, actual_threads
    cdef mpz_t p_c, g_c, k_all_c, p_minus_one
    cdef mpz_t* out_g = <mpz_t*>malloc(n * sizeof(mpz_t))
    cdef mpz_t* out_k = <mpz_t*>malloc(n * sizeof(mpz_t))
    cdef gmp_randstate_t* rs_array
    cdef mpz_t* s_array
    cdef object new_c1, new_c2

    if not (out_g and out_k):
        raise MemoryError("Failed to allocate mask pool arrays")

    try:
        for i in range(n):
            mpz_init(out_g[i])
            mpz_init(out_k[i])

        mpz_init(p_c)
        mpz_init(g_c)
        mpz_init(k_all_c)
        mpz_init(p_minus_one)

        mpz_set(p_c, get_mpz_ptr(p))
        mpz_set(g_c, get_mpz_ptr(g))
        mpz_set(k_all_c, get_mpz_ptr(k_all))
        mpz_sub_ui(p_minus_one, p_c, 1)

        actual_threads = min(num_threads, n)
        if actual_threads <= 0:
            actual_threads = 1
        omp_set_num_threads(actual_threads)

        rs_array = <gmp_randstate_t*>malloc(actual_threads * sizeof(gmp_randstate_t))
        s_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        if not (rs_array and s_array):
            raise MemoryError("Failed to allocate thread-local state for mask pool")

        for tid in range(actual_threads):
            gmp_randinit_default(rs_array[tid])
            gmp_randseed_ui(rs_array[tid], <uint64_t>seed + <uint64_t>tid)
            mpz_init(s_array[tid])

        with nogil:
            for i in prange(n, schedule='dynamic'):
                tid = omp_get_thread_num()
                # Draw s uniformly in [1, p-1]
                mpz_urandomm(s_array[tid], rs_array[tid], p_minus_one)
                mpz_add_ui(s_array[tid], s_array[tid], 1)
                # g^s mod p
                mpz_powm(out_g[i], g_c, s_array[tid], p_c)
                # k_all^s mod p
                mpz_powm(out_k[i], k_all_c, s_array[tid], p_c)

        for tid in range(actual_threads):
            gmp_randclear(rs_array[tid])
            mpz_clear(s_array[tid])
        free(rs_array)
        free(s_array)

        mpz_clear(p_c)
        mpz_clear(g_c)
        mpz_clear(k_all_c)
        mpz_clear(p_minus_one)

        # Unpack back to Python lists. Pre-size with None to avoid list realloc.
        c1_masks = [None] * n
        c2_masks = [None] * n
        for i in range(n):
            new_c1 = create_gmpy2_mpz_from_str(out_g[i])
            new_c2 = create_gmpy2_mpz_from_str(out_k[i])
            c1_masks[i] = new_c1
            c2_masks[i] = new_c2

        for i in range(n):
            mpz_clear(out_g[i])
            mpz_clear(out_k[i])

    finally:
        free(out_g)
        free(out_k)

    return c1_masks, c2_masks


def refresh_entries_inplace_with_masks(entries, p, c1_masks, c2_masks, num_threads=4):
    """
    Apply pre-computed refresh masks to entries in-place.

    Mirrors refresh_entries_inplace but skips the two fixed-base powmods per
    pair. c1_masks[i] must equal g^s_i mod p and c2_masks[i] must equal
    k_all^s_i mod p for an independent random s_i bound to this worker.

    The caller is responsible for:
      * Reserving len(c1_masks) == len(c2_masks) >= total_pairs(entries).
      * Freshness: each mask is consumed at most once per session.

    No shuffle is performed here; callers shuffle externally (same contract as
    refresh_entries_inplace).
    """
    import gmpy2

    if not entries:
        return

    cdef int num_entries = len(entries)
    cdef int total_pairs = 0
    cdef int available_masks = len(c1_masks)

    for entry in entries:
        total_pairs += 1
        total_pairs += len(entry.ZeroEncoding)
        total_pairs += len(entry.OneEncoding)

    if total_pairs == 0:
        return

    if len(c2_masks) < total_pairs or available_masks < total_pairs:
        raise ValueError(
            f"Mask pool too small: need {total_pairs} masks, "
            f"got c1={available_masks}, c2={len(c2_masks)}"
        )

    cdef mpz_t* c1_in = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_in = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c1_mask = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_mask = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c1_out = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef mpz_t* c2_out = <mpz_t*>malloc(total_pairs * sizeof(mpz_t))
    cdef PairInfo* pair_info = <PairInfo*>malloc(total_pairs * sizeof(PairInfo))

    if not (c1_in and c2_in and c1_mask and c2_mask and c1_out and c2_out and pair_info):
        raise MemoryError("Failed to allocate mask-apply arrays")

    cdef int i, j, pair_idx = 0
    cdef int tid, actual_threads, entry_idx, pair_type, offset
    cdef mpz_t p_c
    cdef mpz_t* tmp_array
    cdef object new_c1, new_c2

    try:
        for i in range(total_pairs):
            mpz_init(c1_in[i])
            mpz_init(c2_in[i])
            mpz_init(c1_mask[i])
            mpz_init(c2_mask[i])
            mpz_init(c1_out[i])
            mpz_init(c2_out[i])

        pair_idx = 0
        for i, entry in enumerate(entries):
            mpz_set(c1_in[pair_idx], get_mpz_ptr(entry.ID[0]))
            mpz_set(c2_in[pair_idx], get_mpz_ptr(entry.ID[1]))
            mpz_set(c1_mask[pair_idx], get_mpz_ptr(c1_masks[pair_idx]))
            mpz_set(c2_mask[pair_idx], get_mpz_ptr(c2_masks[pair_idx]))
            pair_info[pair_idx].entry_idx = i
            pair_info[pair_idx].pair_type = 0
            pair_info[pair_idx].offset = 0
            pair_idx += 1

            for j, pair in enumerate(entry.ZeroEncoding):
                mpz_set(c1_in[pair_idx], get_mpz_ptr(pair[0]))
                mpz_set(c2_in[pair_idx], get_mpz_ptr(pair[1]))
                mpz_set(c1_mask[pair_idx], get_mpz_ptr(c1_masks[pair_idx]))
                mpz_set(c2_mask[pair_idx], get_mpz_ptr(c2_masks[pair_idx]))
                pair_info[pair_idx].entry_idx = i
                pair_info[pair_idx].pair_type = 1
                pair_info[pair_idx].offset = j
                pair_idx += 1

            for j, pair in enumerate(entry.OneEncoding):
                mpz_set(c1_in[pair_idx], get_mpz_ptr(pair[0]))
                mpz_set(c2_in[pair_idx], get_mpz_ptr(pair[1]))
                mpz_set(c1_mask[pair_idx], get_mpz_ptr(c1_masks[pair_idx]))
                mpz_set(c2_mask[pair_idx], get_mpz_ptr(c2_masks[pair_idx]))
                pair_info[pair_idx].entry_idx = i
                pair_info[pair_idx].pair_type = 2
                pair_info[pair_idx].offset = j
                pair_idx += 1

        mpz_init(p_c)
        mpz_set(p_c, get_mpz_ptr(p))

        actual_threads = min(num_threads, total_pairs)
        if actual_threads <= 0:
            actual_threads = 1
        omp_set_num_threads(actual_threads)

        tmp_array = <mpz_t*>malloc(actual_threads * sizeof(mpz_t))
        if not tmp_array:
            raise MemoryError("Failed to allocate thread-local tmp for mask apply")
        for tid in range(actual_threads):
            mpz_init(tmp_array[tid])

        with nogil:
            for i in prange(total_pairs, schedule='dynamic'):
                tid = omp_get_thread_num()
                # c1_out = (c1_in * c1_mask) mod p
                mpz_mul(tmp_array[tid], c1_in[i], c1_mask[i])
                mpz_fdiv_r(c1_out[i], tmp_array[tid], p_c)
                # c2_out = (c2_in * c2_mask) mod p
                mpz_mul(tmp_array[tid], c2_in[i], c2_mask[i])
                mpz_fdiv_r(c2_out[i], tmp_array[tid], p_c)

        for tid in range(actual_threads):
            mpz_clear(tmp_array[tid])
        free(tmp_array)
        mpz_clear(p_c)

        for i in range(total_pairs):
            entry_idx = pair_info[i].entry_idx
            pair_type = pair_info[i].pair_type
            offset = pair_info[i].offset
            entry = entries[entry_idx]

            new_c1 = create_gmpy2_mpz_from_str(c1_out[i])
            new_c2 = create_gmpy2_mpz_from_str(c2_out[i])

            if pair_type == 0:
                entry.ID = [new_c1, new_c2]
            elif pair_type == 1:
                entry.ZeroEncoding[offset] = [new_c1, new_c2]
            elif pair_type == 2:
                entry.OneEncoding[offset] = [new_c1, new_c2]

        for i in range(total_pairs):
            mpz_clear(c1_in[i])
            mpz_clear(c2_in[i])
            mpz_clear(c1_mask[i])
            mpz_clear(c2_mask[i])
            mpz_clear(c1_out[i])
            mpz_clear(c2_out[i])

    finally:
        free(c1_in)
        free(c2_in)
        free(c1_mask)
        free(c2_mask)
        free(c1_out)
        free(c2_out)
        free(pair_info)
