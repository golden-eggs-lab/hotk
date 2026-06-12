# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: embedsignature=True

from libc.stdint cimport uintptr_t
from libc.stdlib cimport malloc, free
from libc.stddef cimport size_t
from cython.parallel cimport prange
cimport cython

cdef extern from "openssl/ec.h":
    ctypedef struct EC_GROUP:
        pass
    ctypedef struct EC_POINT:
        pass

    EC_POINT* EC_POINT_new(const EC_GROUP* group) nogil
    void EC_POINT_free(EC_POINT* point) nogil
    int EC_POINT_add(const EC_GROUP* group, EC_POINT* r,
                     const EC_POINT* a, const EC_POINT* b, void* ctx) nogil

cdef extern from "openssl/bn.h":
    ctypedef struct BN_CTX:
        pass

    BN_CTX* BN_CTX_new() nogil
    void BN_CTX_free(BN_CTX* c) nogil

cdef extern from "omp.h":
    int omp_get_thread_num() nogil
    void omp_set_num_threads(int num_threads) nogil


def refresh_entries_ec_with_masks(entries, c1_masks, c2_masks, unsigned int num_threads=4):
    """Batch EC point-add kernel for RefreshMixnet mask-apply.

    Flattens EntryStorage ciphertext pairs in Python order, performs all
    (R+mask_R, S+mask_S) additions in C/OpenSSL, then rebuilds Python ECPoint
    wrappers in the same order.
    """
    from security.ec_elgamal import _group_ptr_value, _point_ptr_value, _point_from_addr

    cdef Py_ssize_t total_pairs = 0
    cdef object entry
    cdef object ct
    for entry in entries:
        total_pairs += 1 + len(entry.ZeroEncoding) + len(entry.OneEncoding)

    if total_pairs == 0:
        return entries
    if len(c1_masks) != total_pairs or len(c2_masks) != total_pairs:
        raise ValueError(
            f"mask length mismatch: need {total_pairs}, got c1={len(c1_masks)}, c2={len(c2_masks)}"
        )

    cdef uintptr_t* ct_r = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef uintptr_t* ct_s = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef uintptr_t* mask_r = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef uintptr_t* mask_s = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef uintptr_t* out_r = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef uintptr_t* out_s = <uintptr_t*>malloc(total_pairs * cython.sizeof(uintptr_t))
    cdef BN_CTX** ctxs = <BN_CTX**>malloc(num_threads * cython.sizeof(uintptr_t))
    cdef int ok = 1
    cdef Py_ssize_t i = 0
    cdef Py_ssize_t idx = 0
    cdef int tid = 0
    cdef uintptr_t group_addr = <uintptr_t>_group_ptr_value()
    cdef EC_GROUP* group = <EC_GROUP*>group_addr

    if (
        ct_r == NULL or ct_s == NULL or mask_r == NULL or mask_s == NULL
        or out_r == NULL or out_s == NULL or ctxs == NULL
    ):
        if ct_r != NULL:
            free(ct_r)
        if ct_s != NULL:
            free(ct_s)
        if mask_r != NULL:
            free(mask_r)
        if mask_s != NULL:
            free(mask_s)
        if out_r != NULL:
            free(out_r)
        if out_s != NULL:
            free(out_s)
        if ctxs != NULL:
            free(ctxs)
        raise MemoryError("Failed to allocate EC batch-add arrays")

    try:
        idx = 0
        for entry in entries:
            ct_r[idx] = <uintptr_t>_point_ptr_value(entry.ID[0])
            ct_s[idx] = <uintptr_t>_point_ptr_value(entry.ID[1])
            mask_r[idx] = <uintptr_t>_point_ptr_value(c1_masks[idx])
            mask_s[idx] = <uintptr_t>_point_ptr_value(c2_masks[idx])
            idx += 1

            for ct in entry.ZeroEncoding:
                ct_r[idx] = <uintptr_t>_point_ptr_value(ct[0])
                ct_s[idx] = <uintptr_t>_point_ptr_value(ct[1])
                mask_r[idx] = <uintptr_t>_point_ptr_value(c1_masks[idx])
                mask_s[idx] = <uintptr_t>_point_ptr_value(c2_masks[idx])
                idx += 1

            for ct in entry.OneEncoding:
                ct_r[idx] = <uintptr_t>_point_ptr_value(ct[0])
                ct_s[idx] = <uintptr_t>_point_ptr_value(ct[1])
                mask_r[idx] = <uintptr_t>_point_ptr_value(c1_masks[idx])
                mask_s[idx] = <uintptr_t>_point_ptr_value(c2_masks[idx])
                idx += 1

        with nogil:
            omp_set_num_threads(num_threads)
            for i in range(num_threads):
                ctxs[i] = BN_CTX_new()
                if ctxs[i] == NULL:
                    ok = 0

            if ok:
                for i in prange(total_pairs, schedule='static'):
                    tid = omp_get_thread_num()
                    out_r[i] = <uintptr_t>EC_POINT_new(group)
                    out_s[i] = <uintptr_t>EC_POINT_new(group)
                    if out_r[i] == 0 or out_s[i] == 0:
                        ok = 0
                    elif EC_POINT_add(
                        group,
                        <EC_POINT*>out_r[i],
                        <EC_POINT*>ct_r[i],
                        <EC_POINT*>mask_r[i],
                        <void*>ctxs[tid],
                    ) != 1:
                        ok = 0
                    elif EC_POINT_add(
                        group,
                        <EC_POINT*>out_s[i],
                        <EC_POINT*>ct_s[i],
                        <EC_POINT*>mask_s[i],
                        <void*>ctxs[tid],
                    ) != 1:
                        ok = 0

            for i in range(num_threads):
                if ctxs[i] != NULL:
                    BN_CTX_free(ctxs[i])
                    ctxs[i] = NULL

        if not ok:
            for i in range(total_pairs):
                if out_r[i] != 0:
                    EC_POINT_free(<EC_POINT*>out_r[i])
                    out_r[i] = 0
                if out_s[i] != 0:
                    EC_POINT_free(<EC_POINT*>out_s[i])
                    out_s[i] = 0
            raise RuntimeError("EC batch-add kernel failed")

        idx = 0
        for entry in entries:
            entry.ID = [
                _point_from_addr(out_r[idx]),
                _point_from_addr(out_s[idx]),
            ]
            out_r[idx] = 0
            out_s[idx] = 0
            idx += 1

            entry.ZeroEncoding = [
                [
                    _point_from_addr(out_r[j]),
                    _point_from_addr(out_s[j]),
                ]
                for j in range(idx, idx + len(entry.ZeroEncoding))
            ]
            for i in range(idx, idx + len(entry.ZeroEncoding)):
                out_r[i] = 0
                out_s[i] = 0
            idx += len(entry.ZeroEncoding)

            entry.OneEncoding = [
                [
                    _point_from_addr(out_r[j]),
                    _point_from_addr(out_s[j]),
                ]
                for j in range(idx, idx + len(entry.OneEncoding))
            ]
            for i in range(idx, idx + len(entry.OneEncoding)):
                out_r[i] = 0
                out_s[i] = 0
            idx += len(entry.OneEncoding)

        return entries
    finally:
        if out_r != NULL:
            for i in range(total_pairs):
                if out_r[i] != 0:
                    EC_POINT_free(<EC_POINT*>out_r[i])
            free(out_r)
        if out_s != NULL:
            for i in range(total_pairs):
                if out_s[i] != 0:
                    EC_POINT_free(<EC_POINT*>out_s[i])
            free(out_s)
        if ct_r != NULL:
            free(ct_r)
        if ct_s != NULL:
            free(ct_s)
        if mask_r != NULL:
            free(mask_r)
        if mask_s != NULL:
            free(mask_s)
        if ctxs != NULL:
            free(ctxs)
