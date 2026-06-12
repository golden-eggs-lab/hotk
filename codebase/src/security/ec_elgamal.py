"""
EC-ElGamal over NIST P-256 (OpenSSL backend) for horizontal-mode FedTopK.

Drop-in replacement for mod-p ElGamal in horizontal partition mode.
Uses OpenSSL's libcrypto via ctypes for C-speed scalar multiplication.

Ciphertext format:  ECPoint pair [R, S]  (replaces mod-p [gr, m] pair)
  - Encrypt(M, Y, r):  R = r*G,  S = M + r*Y
  - Decrypt(R, S, sk):  M = S - sk*R

Security level: ~128-bit (NIST P-256), >= 2048-bit RSA/ElGamal (~112-bit).
"""
from __future__ import annotations
import ctypes
import ctypes.util
import secrets
import random
import threading
import time
from typing import Optional, List
import pickle
from concurrent.futures import ThreadPoolExecutor
import seed_control

# ===================================================================
# OpenSSL ctypes bindings
# ===================================================================

_lib_path = ctypes.util.find_library("crypto")
if _lib_path is None:
    raise RuntimeError("libcrypto (OpenSSL) not found")
_crypto = ctypes.CDLL(_lib_path)

NID_X9_62_prime256v1 = 415  # P-256

class _EC_GROUP(ctypes.Structure):
    pass
class _EC_POINT(ctypes.Structure):
    pass
class _BN_CTX(ctypes.Structure):
    pass
class _BIGNUM(ctypes.Structure):
    pass

EC_GROUP_p = ctypes.POINTER(_EC_GROUP)
EC_POINT_p = ctypes.POINTER(_EC_POINT)
BN_CTX_p   = ctypes.POINTER(_BN_CTX)
BIGNUM_p   = ctypes.POINTER(_BIGNUM)

_crypto.EC_GROUP_new_by_curve_name.restype = EC_GROUP_p
_crypto.EC_GROUP_new_by_curve_name.argtypes = [ctypes.c_int]
_crypto.EC_POINT_new.restype = EC_POINT_p
_crypto.EC_POINT_new.argtypes = [EC_GROUP_p]
_crypto.EC_POINT_free.restype = None
_crypto.EC_POINT_free.argtypes = [EC_POINT_p]
_crypto.EC_POINT_dup.restype = EC_POINT_p
_crypto.EC_POINT_dup.argtypes = [EC_POINT_p, EC_GROUP_p]
_crypto.EC_POINT_copy.restype = ctypes.c_int
_crypto.EC_POINT_copy.argtypes = [EC_POINT_p, EC_POINT_p]
_crypto.EC_POINT_add.restype = ctypes.c_int
_crypto.EC_POINT_add.argtypes = [EC_GROUP_p, EC_POINT_p, EC_POINT_p, EC_POINT_p, BN_CTX_p]
_crypto.EC_POINT_mul.restype = ctypes.c_int
_crypto.EC_POINT_mul.argtypes = [EC_GROUP_p, EC_POINT_p, BIGNUM_p, EC_POINT_p, BIGNUM_p, BN_CTX_p]
# EC_POINTs_make_affine: batch convert n EC_POINT objects to affine coordinates
# using Montgomery's batch-inversion trick (O(n) field mults + 1 field inversion).
# NOTE: Benchmarking shows this provides NO speedup for NIST P-256 on OpenSSL 3.0
# because EC_GFp_nistp256_method uses a specialized scalar-mult algorithm that is
# already optimal for arbitrary-coordinate input points.  Retained for completeness
# and in case a generic-curve backend is ever used instead.
_crypto.EC_POINTs_make_affine.restype = ctypes.c_int
_crypto.EC_POINTs_make_affine.argtypes = [EC_GROUP_p, ctypes.c_size_t,
                                          ctypes.POINTER(EC_POINT_p), BN_CTX_p]
_crypto.EC_POINT_invert.restype = ctypes.c_int
_crypto.EC_POINT_invert.argtypes = [EC_GROUP_p, EC_POINT_p, BN_CTX_p]
_crypto.EC_POINT_is_at_infinity.restype = ctypes.c_int
_crypto.EC_POINT_is_at_infinity.argtypes = [EC_GROUP_p, EC_POINT_p]
_crypto.EC_POINT_set_affine_coordinates.restype = ctypes.c_int
_crypto.EC_POINT_set_affine_coordinates.argtypes = [EC_GROUP_p, EC_POINT_p, BIGNUM_p, BIGNUM_p, BN_CTX_p]
_crypto.EC_POINT_get_affine_coordinates.restype = ctypes.c_int
_crypto.EC_POINT_get_affine_coordinates.argtypes = [EC_GROUP_p, EC_POINT_p, BIGNUM_p, BIGNUM_p, BN_CTX_p]
_crypto.EC_POINT_set_to_infinity.restype = ctypes.c_int
_crypto.EC_POINT_set_to_infinity.argtypes = [EC_GROUP_p, EC_POINT_p]
_crypto.EC_POINT_point2oct.restype = ctypes.c_size_t
_crypto.EC_POINT_point2oct.argtypes = [EC_GROUP_p, EC_POINT_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t, BN_CTX_p]
_crypto.EC_POINT_oct2point.restype = ctypes.c_int
_crypto.EC_POINT_oct2point.argtypes = [EC_GROUP_p, EC_POINT_p, ctypes.c_char_p, ctypes.c_size_t, BN_CTX_p]
_crypto.EC_GROUP_get0_generator.restype = EC_POINT_p
_crypto.EC_GROUP_get0_generator.argtypes = [EC_GROUP_p]
_crypto.EC_GROUP_get_order.restype = ctypes.c_int
_crypto.EC_GROUP_get_order.argtypes = [EC_GROUP_p, BIGNUM_p, BN_CTX_p]
_crypto.EC_GROUP_free.restype = None
_crypto.EC_GROUP_free.argtypes = [EC_GROUP_p]
_crypto.BN_CTX_new.restype = BN_CTX_p
_crypto.BN_CTX_free.restype = None
_crypto.BN_CTX_free.argtypes = [BN_CTX_p]
_crypto.BN_new.restype = BIGNUM_p
_crypto.BN_free.restype = None
_crypto.BN_free.argtypes = [BIGNUM_p]
_crypto.BN_bin2bn.restype = BIGNUM_p
_crypto.BN_bin2bn.argtypes = [ctypes.c_char_p, ctypes.c_int, BIGNUM_p]
_crypto.BN_bn2bin.restype = ctypes.c_int
_crypto.BN_bn2bin.argtypes = [BIGNUM_p, ctypes.c_char_p]
_crypto.BN_num_bits.restype = ctypes.c_int
_crypto.BN_num_bits.argtypes = [BIGNUM_p]
POINT_CONVERSION_UNCOMPRESSED = 4

# OpenSSL EC/BIGNUM objects used below are shared globally (group/context).
# Protect all direct libcrypto EC operations with a process-local lock to avoid
# races across gRPC worker threads during pickle/unpickle and point arithmetic.
_EC_LOCK = threading.RLock()

# Thread-local BN_CTX for use in lock-free bulk encryption paths.
# BN_CTX is NOT thread-safe when shared; each thread must have its own.
# EC_GROUP, EC_POINT_new/free, and BN_new/free ARE thread-safe in OpenSSL 3.x.
_enc_local = threading.local()

def _thread_ctx() -> "BN_CTX_p":
    """Return a per-thread BN_CTX, creating one on first access."""
    if not hasattr(_enc_local, 'ctx'):
        _enc_local.ctx = _crypto.BN_CTX_new()
    return _enc_local.ctx


def _group_ptr_value() -> int:
    """Return the raw EC_GROUP* address for the shared P-256 group."""
    return ctypes.cast(_grp()._group, ctypes.c_void_p).value


def _point_ptr_value(pt: "ECPoint") -> int:
    """Return the raw EC_POINT* address for an ECPoint wrapper."""
    return ctypes.cast(pt._ptr, ctypes.c_void_p).value


def _point_from_addr(addr: int) -> "ECPoint":
    """Wrap an owned EC_POINT* address into an ECPoint Python object."""
    p = ECPoint.__new__(ECPoint)
    p._ptr = ctypes.cast(int(addr), EC_POINT_p)
    return p

def _BN_num_bytes(bn):
    return (_crypto.BN_num_bits(bn) + 7) // 8

# ===================================================================
# Singleton curve group (shared across all instances)
# ===================================================================

class _CurveGroup:
    """Lazy-initialized singleton for the P-256 EC group."""
    _instance = None

    def __new__(cls):
        with _EC_LOCK:
            if cls._instance is None:
                obj = super().__new__(cls)
                obj._group = _crypto.EC_GROUP_new_by_curve_name(NID_X9_62_prime256v1)
                if not obj._group:
                    raise RuntimeError("Failed to create P-256 EC group")
                obj._ctx = _crypto.BN_CTX_new()
                bn_order = _crypto.BN_new()
                _crypto.EC_GROUP_get_order(obj._group, bn_order, obj._ctx)
                n_bytes = _BN_num_bytes(bn_order)
                buf = ctypes.create_string_buffer(n_bytes)
                _crypto.BN_bn2bin(bn_order, buf)
                obj.order = int.from_bytes(buf.raw, "big")
                _crypto.BN_free(bn_order)
                obj._order_bytes = (obj.order.bit_length() + 7) // 8
                gen_ptr = _crypto.EC_GROUP_get0_generator(obj._group)
                obj.G_ptr = _crypto.EC_POINT_dup(gen_ptr, obj._group)
                cls._instance = obj
        return cls._instance

    def int_to_bn(self, val: int) -> BIGNUM_p:
        with _EC_LOCK:
            val = int(val)
            if val < 0:
                val = val % self.order
            b = val.to_bytes(max((val.bit_length() + 7) // 8, 1), "big")
            bn = _crypto.BN_new()
            _crypto.BN_bin2bn(b, len(b), bn)
            return bn

    def bn_to_int(self, bn) -> int:
        with _EC_LOCK:
            n = _BN_num_bytes(bn)
            if n == 0:
                return 0
            buf = ctypes.create_string_buffer(n)
            _crypto.BN_bn2bin(bn, buf)
            return int.from_bytes(buf.raw, "big")

_GRP = None
def _grp() -> _CurveGroup:
    global _GRP
    if _GRP is None:
        _GRP = _CurveGroup()
    return _GRP

# ===================================================================
# ECPoint  — wraps OpenSSL EC_POINT with arithmetic operators
# ===================================================================

class ECPoint:
    """
    Immutable-ish wrapper around an OpenSSL EC_POINT on P-256.
    Supports: +, -, neg, scalar *, ==, pickle, is_inf.
    """
    __slots__ = ("_ptr",)

    def __init__(self, ptr: EC_POINT_p = None):
        with _EC_LOCK:
            if ptr is None:
                self._ptr = _crypto.EC_POINT_new(_grp()._group)
                _crypto.EC_POINT_set_to_infinity(_grp()._group, self._ptr)
            else:
                self._ptr = ptr

    @staticmethod
    def generator() -> "ECPoint":
        with _EC_LOCK:
            p = ECPoint.__new__(ECPoint)
            p._ptr = _crypto.EC_POINT_dup(_grp().G_ptr, _grp()._group)
            return p

    @staticmethod
    def from_scalar(m: int) -> "ECPoint":
        """Encode integer m as curve point: m * G."""
        with _EC_LOCK:
            g = _grp()
            r = ECPoint.__new__(ECPoint)
            r._ptr = _crypto.EC_POINT_new(g._group)
            bn_k = g.int_to_bn(m % g.order)
            _crypto.EC_POINT_mul(g._group, r._ptr, bn_k, None, None, g._ctx)
            _crypto.BN_free(bn_k)
            return r

    def is_inf(self) -> bool:
        with _EC_LOCK:
            return _crypto.EC_POINT_is_at_infinity(_grp()._group, self._ptr) == 1

    def copy(self) -> "ECPoint":
        with _EC_LOCK:
            p = ECPoint.__new__(ECPoint)
            p._ptr = _crypto.EC_POINT_dup(self._ptr, _grp()._group)
            return p

    def __add__(self, other: "ECPoint") -> "ECPoint":
        with _EC_LOCK:
            g = _grp()
            r = ECPoint.__new__(ECPoint)
            r._ptr = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_add(g._group, r._ptr, self._ptr, other._ptr, g._ctx)
            return r

    def __neg__(self) -> "ECPoint":
        with _EC_LOCK:
            r = self.copy()
            _crypto.EC_POINT_invert(_grp()._group, r._ptr, _grp()._ctx)
            return r

    def __sub__(self, other: "ECPoint") -> "ECPoint":
        return self + (-other)

    def __rmul__(self, scalar: int) -> "ECPoint":
        """scalar * Point via EC_POINT_mul."""
        with _EC_LOCK:
            g = _grp()
            r = ECPoint.__new__(ECPoint)
            r._ptr = _crypto.EC_POINT_new(g._group)
            bn_k = g.int_to_bn(scalar % g.order)
            _crypto.EC_POINT_mul(g._group, r._ptr, None, self._ptr, bn_k, g._ctx)
            _crypto.BN_free(bn_k)
            return r

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ECPoint):
            return False
        if self.is_inf() and other.is_inf():
            return True
        if self.is_inf() or other.is_inf():
            return False
        return self._to_bytes() == other._to_bytes()

    def __hash__(self):
        return hash(self._to_bytes())

    def _to_bytes(self) -> bytes:
        with _EC_LOCK:
            g = _grp()
            buf_len = _crypto.EC_POINT_point2oct(g._group, self._ptr, POINT_CONVERSION_UNCOMPRESSED, None, 0, g._ctx)
            buf = ctypes.create_string_buffer(buf_len)
            _crypto.EC_POINT_point2oct(g._group, self._ptr, POINT_CONVERSION_UNCOMPRESSED, buf, buf_len, g._ctx)
            return buf.raw

    @staticmethod
    def _from_bytes(data: bytes) -> "ECPoint":
        with _EC_LOCK:
            g = _grp()
            p = ECPoint.__new__(ECPoint)
            p._ptr = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_oct2point(g._group, p._ptr, data, len(data), g._ctx)
            return p

    def __getstate__(self):
        if self.is_inf():
            return b'\x00'
        return self._to_bytes()

    def __setstate__(self, state):
        with _EC_LOCK:
            if state == b'\x00':
                self._ptr = _crypto.EC_POINT_new(_grp()._group)
                _crypto.EC_POINT_set_to_infinity(_grp()._group, self._ptr)
            else:
                g = _grp()
                self._ptr = _crypto.EC_POINT_new(g._group)
                _crypto.EC_POINT_oct2point(g._group, self._ptr, state, len(state), g._ctx)

    def __del__(self):
        with _EC_LOCK:
            if hasattr(self, "_ptr") and self._ptr:
                _crypto.EC_POINT_free(self._ptr)

    def __repr__(self):
        if self.is_inf():
            return "ECPoint(O)"
        b = self._to_bytes()
        return f"ECPoint({b[:8].hex()}...)"

# ===================================================================
# ECElGamalKey — replaces ElGamal instance for a worker in horizontal mode
# ===================================================================

class ECEKey:
    """Replaces EKey for horizontal EC mode. Holds sk (int) and pk (ECPoint)."""
    __slots__ = ("x", "k")

    def __init__(self, sk: int = None, pk: ECPoint = None):
        self.x = sk
        self.k = pk

class ECElGamal:
    """
    EC-ElGamal over P-256, API-compatible with the mod-p ElGamal class
    for all horizontal-mode operations.

    Attributes mirroring mod-p ElGamal:
        p       -> order (int) — group order n
        g       -> G (ECPoint) — generator
        x       -> sk (int) — private key scalar
        k       -> pk (ECPoint) — public key = sk * G
        inverse -> sk (reused for decrypt: S - sk*R)
        mpk     -> combined public key (ECPoint)
    """

    def __init__(self):
        g = _grp()
        self.p = g.order       # group order (used where code references ElGamalInfo.p for random range)
        self.g = ECPoint.generator()
        self.x = None          # private key
        self.k = None          # public key
        self.inverse = None    # same as sk (for API compat)
        self.mpk = None        # combined public key
        self.clen = 33         # compressed point size (for compat)

    def key_gen(self):
        g = _grp()
        self.x = seed_control.randbelow(g.order - 1, "ec_keygen") + 1
        self.k = self.x * self.g
        self.inverse = self.x
        self._test()

    def get_ekey(self) -> ECEKey:
        return ECEKey(sk=self.x, pk=self.k)

    def compute_mpk(self, ekeys):
        """Compute combined public key Y_total = sum(Y_i)."""
        self.mpk = ekeys[0].k.copy()
        for ek in ekeys[1:]:
            self.mpk = self.mpk + ek.k

    def gen_r(self) -> int:
        """Generate random scalar in [1, order)."""
        return seed_control.randbelow(_grp().order - 1, "ec_gen_r") + 1

    def encrypt(self, v, k_or_pk, r=None):
        """
        Encrypt point-encoded value v under public key k_or_pk.

        Args:
            v: int or ECPoint. If int, encoded as v*G first.
            k_or_pk: ECPoint (public key Y)
            r: optional randomness scalar

        Returns:
            (R, S) — ECPoint pair
        """
        if r is None:
            r = self.gen_r()
        if isinstance(v, int):
            M = ECPoint.from_scalar(v)
        else:
            M = v
        R = r * self.g
        rY = r * k_or_pk
        S = M + rY
        return R, S

    def decrypt(self, R, S):
        """Decrypt: M = S - sk*R. Returns ECPoint."""
        skR = self.x * R
        return S - skR

    def _test(self):
        v_int = seed_control.randint(1, 100000, "ec_test")
        M = ECPoint.from_scalar(v_int)
        R, S = self.encrypt(M, self.k)
        dec = self.decrypt(R, S)
        assert dec == M, "EC-ElGamal self-test failed"

    # --- Horizontal encoding encryption (mirrors mod-p EncryptScores) ---

    def encrypt_with_layered_keys(self, v_point: ECPoint, pub_keys: list, r: int) -> tuple:
        """
        Encrypt v_point under multiple public keys with shared r.
        Equivalent to iterative ElGamal.encrypt(m, pk_w, r) in mod-p.

        Result: (r*G, v_point + r*Y_total) where Y_total = sum(pk_i)
        """
        R = r * self.g
        rY_sum = ECPoint()  # identity
        for pk in pub_keys:
            rY_sum = rY_sum + (r * pk)
        S = v_point + rY_sum
        return R, S

    # --- Mixnet operations ---

    def refresh_ciphertext(self, ct_R: ECPoint, ct_S: ECPoint, k_all: ECPoint) -> tuple:
        """
        Re-randomize a ciphertext (R, S) under combined key k_all.
        Equivalent to mod-p: (R * g^s, S * k_all^s)
        EC version: (R + s*G, S + s*Y_total)
        """
        s = self.gen_r()
        new_R = ct_R + (s * self.g)
        new_S = ct_S + (s * k_all)
        return new_R, new_S

    def multiplicative_mixnet_step(self, ct_R: ECPoint, ct_S: ECPoint, sk_blind: int) -> tuple:
        """
        One hop of MultiplicativeMixnet (ratio test):
          1. Partial decrypt: M_partial = S - sk*R
          2. Scalar blind: (sk_blind * R, sk_blind * M_partial)

        Returns new (R', S') ciphertext.
        """
        skR = self.x * ct_R
        M_partial = ct_S - skR
        new_R = sk_blind * ct_R
        new_S = sk_blind * M_partial
        return new_R, new_S

    def decryption_mixnet_step(self, ct_R: ECPoint, ct_S: ECPoint) -> tuple:
        """
        One hop of DecryptionMixnet: partial decrypt only.
        Returns (R, S - sk*R).
        """
        skR = self.x * ct_R
        return ct_R, ct_S - skR

    def check_equality(self, S: ECPoint) -> bool:
        """After full ring processing, check if decrypted S is identity (equality)."""
        return S.is_inf()


# ===================================================================
# Module-level helpers for compatibility
# ===================================================================

def ec_order() -> int:
    return _grp().order

def ec_gen_r() -> int:
    return seed_control.randbelow(_grp().order - 1, "ec_gen_r") + 1

# ===================================================================
# Lock-free bulk encryption (for parallel EncryptScores)
# ===================================================================

def encrypt_bulk_nolock(m_int: int, Y_total_ptr, r_int: int, g_order: int):
    """Encrypt one encoding value without the global _EC_LOCK.

    Uses a **thread-local BN_CTX** so multiple threads can call this
    simultaneously — ctypes releases the GIL during C calls, giving real
    C-level parallelism with Python's ThreadPoolExecutor.

    Algorithmic improvements vs. encrypt_with_layered_keys:
      - Y_total must be precomputed once by the caller as sum(pk_i).
        This replaces  num_workers × (r * pk_i)  with  1 × (r * Y_total).
      - Shamir's trick: EC_POINT_mul(group, S, m_bn, Y_total, r_bn, ctx)
        computes  m*G + r*Y_total  in a SINGLE call (~1.5 scalar mults vs 2).

    Per-element scalar-mult cost breakdown:
      Original:  from_scalar (1) + r*G (1) + r*pk×3 (3) = 5 scalar mults
      This fn:   R = r*G  (1) + S = m*G + r*Y_total  (~1.5) = ~2.5 scalar mults
      Speedup:   ~2× algorithmic  ×  up to 4× parallel = up to ~8× total

    Args:
        m_int:       plaintext integer (hash-encoded bit prefix value)
        Y_total_ptr: raw EC_POINT* for the combined public key (pk1+pk2+pk3)
        r_int:       random nonce scalar
        g_order:     group order (for modular reduction of m_int)

    Returns:
        (R, S) — ECPoint pair (freshly allocated, caller owns them)
    """
    g = _grp()
    ctx = _thread_ctx()

    # R = r * G  (generator fixed-point scalar mult)
    r_bytes = r_int.to_bytes((r_int.bit_length() + 7) // 8 or 1, 'big')
    bn_r = _crypto.BN_new()
    _crypto.BN_bin2bn(r_bytes, len(r_bytes), bn_r)
    R_ptr = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, R_ptr, bn_r, None, None, ctx)

    # S = m*G + r*Y_total  (Shamir's simultaneous scalar multiplication)
    m_mod = m_int % g_order
    m_bytes = m_mod.to_bytes((m_mod.bit_length() + 7) // 8 or 1, 'big')
    bn_m = _crypto.BN_new()
    _crypto.BN_bin2bn(m_bytes, len(m_bytes), bn_m)
    S_ptr = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, S_ptr, bn_m, Y_total_ptr, bn_r, ctx)

    _crypto.BN_free(bn_r)
    _crypto.BN_free(bn_m)

    R = ECPoint.__new__(ECPoint)
    R._ptr = R_ptr
    S = ECPoint.__new__(ECPoint)
    S._ptr = S_ptr
    return R, S


def refresh_ciphertext_nolock(ct_R: ECPoint, ct_S: ECPoint, k_all_ptr, s_int: int):
    """Refresh one EC ciphertext without taking the global lock.

    Uses a thread-local BN_CTX so callers can run this concurrently from a
    ThreadPoolExecutor.
    """
    g = _grp()
    ctx = _thread_ctx()

    s_bytes = s_int.to_bytes((s_int.bit_length() + 7) // 8 or 1, 'big')
    bn_s = _crypto.BN_new()
    _crypto.BN_bin2bn(s_bytes, len(s_bytes), bn_s)

    sG = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, sG, bn_s, None, None, ctx)

    sY = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, sY, None, k_all_ptr, bn_s, ctx)

    nR = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_add(g._group, nR, ct_R._ptr, sG, ctx)

    nS = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_add(g._group, nS, ct_S._ptr, sY, ctx)

    _crypto.EC_POINT_free(sG)
    _crypto.EC_POINT_free(sY)
    _crypto.BN_free(bn_s)

    new_R = ECPoint.__new__(ECPoint)
    new_R._ptr = nR
    new_S = ECPoint.__new__(ECPoint)
    new_S._ptr = nS
    return new_R, new_S




def refresh_entry_nolock(entry, k_all_ptr, g_order: int, rng_tag=None):
    """Refresh one EntryStorage in-place without the global lock."""
    tag = "entry" if rng_tag is None else rng_tag
    s = seed_control.stateless_randbelow(g_order - 1, "ec_refresh_nolock", tag, "id") + 1
    entry.ID = list(refresh_ciphertext_nolock(entry.ID[0], entry.ID[1], k_all_ptr, s))

    zero_out = []
    for zi, ct in enumerate(entry.ZeroEncoding):
        s = seed_control.stateless_randbelow(g_order - 1, "ec_refresh_nolock", tag, "zero", zi) + 1
        zero_out.append(list(refresh_ciphertext_nolock(ct[0], ct[1], k_all_ptr, s)))
    entry.ZeroEncoding = zero_out

    one_out = []
    for oi, ct in enumerate(entry.OneEncoding):
        s = seed_control.stateless_randbelow(g_order - 1, "ec_refresh_nolock", tag, "one", oi) + 1
        one_out.append(list(refresh_ciphertext_nolock(ct[0], ct[1], k_all_ptr, s)))
    entry.OneEncoding = one_out

    return entry


def precompute_refresh_mask_nolock(k_all_ptr, g_order: int):
    """Precompute one EC rerandomization mask pair (sG, sY) without locks."""
    s = seed_control.stateless_randbelow(g_order - 1, "ec_refresh_mask_nolock") + 1
    g = _grp()
    ctx = _thread_ctx()

    s_bytes = s.to_bytes((s.bit_length() + 7) // 8 or 1, 'big')
    bn_s = _crypto.BN_new()
    _crypto.BN_bin2bn(s_bytes, len(s_bytes), bn_s)

    sG = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, sG, bn_s, None, None, ctx)

    sY = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_mul(g._group, sY, None, k_all_ptr, bn_s, ctx)
    _crypto.BN_free(bn_s)

    mask_R = ECPoint.__new__(ECPoint)
    mask_R._ptr = sG
    mask_S = ECPoint.__new__(ECPoint)
    mask_S._ptr = sY
    return mask_R, mask_S


def refresh_ciphertext_with_masks_nolock(ct_R: ECPoint, ct_S: ECPoint,
                                         mask_R: ECPoint, mask_S: ECPoint):
    """Refresh one EC ciphertext using precomputed masks, without locks."""
    g = _grp()
    ctx = _thread_ctx()

    nR = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_add(g._group, nR, ct_R._ptr, mask_R._ptr, ctx)

    nS = _crypto.EC_POINT_new(g._group)
    _crypto.EC_POINT_add(g._group, nS, ct_S._ptr, mask_S._ptr, ctx)

    new_R = ECPoint.__new__(ECPoint)
    new_R._ptr = nR
    new_S = ECPoint.__new__(ECPoint)
    new_S._ptr = nS
    return new_R, new_S


def refresh_entry_with_masks_nolock(entry, c1_masks: list, c2_masks: list, offset: int):
    """Refresh one EntryStorage in-place using precomputed EC masks."""
    idx = offset
    entry.ID = list(refresh_ciphertext_with_masks_nolock(
        entry.ID[0], entry.ID[1], c1_masks[idx], c2_masks[idx],
    ))
    idx += 1

    zero_out = []
    for ct in entry.ZeroEncoding:
        zero_out.append(list(refresh_ciphertext_with_masks_nolock(
            ct[0], ct[1], c1_masks[idx], c2_masks[idx],
        )))
        idx += 1
    entry.ZeroEncoding = zero_out

    one_out = []
    for ct in entry.OneEncoding:
        one_out.append(list(refresh_ciphertext_with_masks_nolock(
            ct[0], ct[1], c1_masks[idx], c2_masks[idx],
        )))
        idx += 1
    entry.OneEncoding = one_out
    return entry


class ECMaskPool:
    """Thread-safe offline pool of EC rerandomization masks (sG, sY)."""

    def __init__(self, k_all_point: ECPoint, g_order: int, *, num_threads: int = 4,
                 worker_id: Optional[int] = None) -> None:
        # Keep an owning ECPoint reference so the underlying EC_POINT stays valid
        # for the entire lifetime of the pool.
        self.k_all_point = k_all_point.copy()
        self.g_order = int(g_order)
        self.num_threads = max(1, int(num_threads))
        self.worker_id = worker_id

        self._c1: List[ECPoint] = []
        self._c2: List[ECPoint] = []
        self._cursor = 0
        self._lock = threading.Lock()
        self._refill_thread: Optional[threading.Thread] = None
        self._refill_lock = threading.Lock()

        self._total_precomputed = 0
        self._total_consumed = 0
        self._cumulative_precompute_time = 0.0

    def precompute(self, n: int) -> float:
        if n <= 0:
            return 0.0

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.num_threads) as pool:
            masks = list(
                pool.map(
                    lambda _: precompute_refresh_mask_nolock(self.k_all_point._ptr, self.g_order),
                    range(int(n)),
                )
            )
        elapsed = time.time() - t0

        c1_new = [m[0] for m in masks]
        c2_new = [m[1] for m in masks]
        with self._lock:
            self._c1.extend(c1_new)
            self._c2.extend(c2_new)
            self._total_precomputed += len(c1_new)
            self._cumulative_precompute_time += elapsed
        return elapsed

    def refill_async(self, n: int) -> None:
        if n <= 0:
            return
        with self._refill_lock:
            if self._refill_thread is not None and self._refill_thread.is_alive():
                return
            t = threading.Thread(
                target=self._refill_worker,
                args=(int(n),),
                name=f"ECMaskPoolRefill-{self.worker_id}",
                daemon=True,
            )
            self._refill_thread = t
            t.start()

    def _refill_worker(self, n: int) -> None:
        try:
            self.precompute(n)
        except Exception:
            pass

    def ensure_available(self, required: int, refill_chunk: Optional[int] = None) -> None:
        if required <= 0:
            return
        if self.remaining >= required:
            return
        chunk = refill_chunk if refill_chunk is not None else required
        missing = max(required - self.remaining, chunk)
        self.precompute(missing)

    def reserve(self, n: int):
        if n <= 0:
            return [], []
        with self._lock:
            start = self._cursor
            end = start + n
            have = len(self._c1) - start
            if have < n:
                raise RuntimeError(
                    f"ECMaskPool exhausted: need {n} masks, have {have} "
                    f"(total_precomputed={self._total_precomputed})"
                )
            self._cursor = end
            self._total_consumed += n
            return self._c1[start:end], self._c2[start:end]

    @property
    def remaining(self) -> int:
        with self._lock:
            return len(self._c1) - self._cursor

    @property
    def is_refilling(self) -> bool:
        with self._refill_lock:
            return self._refill_thread is not None and self._refill_thread.is_alive()


# ===================================================================
# Lock-free batch MMB step (for parallel MultiplicativeMixnetBatch)
# ===================================================================

def mmb_step_batch_nolock(pairs: list, sk_int: int, g_order: int) -> list:
    """Process a chunk of comparator pairs through one MMB hop, lock-free.

    For each pair, generates a fresh random blinding scalar sk_blind, then
    for each ciphertext element (R, S):
      1. Partial decrypt:  M_partial = S - sk * R
      2. Blind:            new_R = sk_blind * R,  new_S = sk_blind * M_partial

    Optimizations vs. the Python-level _MultiplicativeMixnet_EC:
      - sk is converted to BN once per call (not per element)
      - sk_blind BN is allocated once per pair (not per element)
      - Uses thread-local BN_CTX, no global _EC_LOCK
      - ctypes releases GIL → real C-level parallelism across threads

    Note on EC_POINTs_make_affine: we benchmarked batch affine conversion
    (Pass-0 on R/S inputs, Pass-1 on Mp intermediates) but measured zero
    speedup on NIST P-256 / OpenSSL 3.0.  The nistp256 specialized scalar-mult
    path is already optimal for arbitrary-coordinate inputs, so batching the
    inversion step provides no benefit here.

    Args:
        pairs:    list of [diff_encoding, []] for this chunk
        sk_int:   worker's private key scalar
        g_order:  EC group order

    Returns:
        list of [processed_encoding, []] in same order
    """
    g = _grp()
    ctx = _thread_ctx()

    sk_bytes = sk_int.to_bytes(32, 'big')
    bn_sk = _crypto.BN_new()
    _crypto.BN_bin2bn(sk_bytes, 32, bn_sk)

    results = []
    for pair_idx, pair in enumerate(pairs):
        encoding = pair[0]
        sk_b = seed_control.stateless_randbelow(g_order - 1, "ec_mmb_nolock", pair_idx) + 1
        skb_bytes = sk_b.to_bytes(32, 'big')
        bn_skb = _crypto.BN_new()
        _crypto.BN_bin2bn(skb_bytes, 32, bn_skb)

        enc_out = []
        for msg_in in encoding:
            R_ptr = msg_in[0]._ptr
            S_ptr = msg_in[1]._ptr

            # sk * R
            skR = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_mul(g._group, skR, None, R_ptr, bn_sk, ctx)

            # M_partial = S + (-(sk*R))
            _crypto.EC_POINT_invert(g._group, skR, ctx)
            Mp = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_add(g._group, Mp, S_ptr, skR, ctx)
            _crypto.EC_POINT_free(skR)

            # new_R = sk_blind * R
            nR = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_mul(g._group, nR, None, R_ptr, bn_skb, ctx)

            # new_S = sk_blind * M_partial
            nS = _crypto.EC_POINT_new(g._group)
            _crypto.EC_POINT_mul(g._group, nS, None, Mp, bn_skb, ctx)
            _crypto.EC_POINT_free(Mp)

            new_R = ECPoint.__new__(ECPoint); new_R._ptr = nR
            new_S = ECPoint.__new__(ECPoint); new_S._ptr = nS
            enc_out.append([new_R, new_S])

        _crypto.BN_free(bn_skb)
        results.append([enc_out, []])

    _crypto.BN_free(bn_sk)
    return results


# ===================================================================
# Discrete-log recovery for small scalars (ID decoding)
# ===================================================================

_DLOG_TABLE = {}
_DLOG_MAX = 0

def build_dlog_table(max_val: int):
    """Pre-compute lookup table {i*G : i} for i in [1, max_val]."""
    global _DLOG_TABLE, _DLOG_MAX
    if max_val <= _DLOG_MAX:
        return
    G = ECPoint.generator()
    current = G.copy()
    for i in range(1, max_val + 1):
        if i > _DLOG_MAX:
            _DLOG_TABLE[current._to_bytes()] = i
        if i < max_val:
            current = current + G
    _DLOG_MAX = max_val

def decode_point(pt: ECPoint, max_val: int = 10000) -> int:
    """Recover scalar m from m*G via lookup table. Returns -1 if not found."""
    if pt.is_inf():
        return 0
    build_dlog_table(max_val)
    key = pt._to_bytes()
    return _DLOG_TABLE.get(key, -1)


# ===================================================================
# Self-test
# ===================================================================

def _self_test():
    print("EC-ElGamal P-256 security module self-test...")

    eg = ECElGamal()
    eg.key_gen()

    # Basic enc/dec
    M = ECPoint.from_scalar(42)
    R, S = eg.encrypt(M, eg.k)
    dec = eg.decrypt(R, S)
    assert dec == M, "enc/dec failed"
    print("  [OK] encrypt/decrypt")

    # Multi-key
    eg2 = ECElGamal(); eg2.key_gen()
    eg3 = ECElGamal(); eg3.key_gen()
    all_pks = [eg.k, eg2.k, eg3.k]
    r = eg.gen_r()
    R, S = eg.encrypt_with_layered_keys(M, all_pks, r)
    S = S - (eg.x * R)
    S = S - (eg2.x * R)
    S = S - (eg3.x * R)
    assert S == M, "multi-key failed"
    print("  [OK] multi-key encrypt/decrypt")

    # Refresh (re-randomize)
    eg.compute_mpk([eg.get_ekey(), eg2.get_ekey(), eg3.get_ekey()])
    R2, S2 = eg.refresh_ciphertext(R, S + (eg.x * R) + (eg2.x * R) + (eg3.x * R), eg.mpk)
    # The refreshed ciphertext should decrypt to the same M
    dec2 = S2 - (eg.x * R2) - (eg2.x * R2) - (eg3.x * R2)
    assert dec2 == M, "refresh failed"
    print("  [OK] refresh (re-randomize)")

    # Multiplicative mixnet step (equality test)
    v = ec_gen_r()
    P_equal = ECPoint.from_scalar(v) - ECPoint.from_scalar(v)  # should be O
    Y_total = eg.mpk
    ct_R, ct_S = eg.encrypt(P_equal, Y_total)
    sk_blind = ec_gen_r()
    ct_R, ct_S = eg.multiplicative_mixnet_step(ct_R, ct_S, sk_blind)
    # Swap to eg2
    eg2_save = eg2.x
    sk_blind2 = ec_gen_r()
    skR2 = eg2.x * ct_R
    M_p2 = ct_S - skR2
    ct_R, ct_S = sk_blind2 * ct_R, sk_blind2 * M_p2
    # Swap to eg3
    skR3 = eg3.x * ct_R
    M_p3 = ct_S - skR3
    sk_blind3 = ec_gen_r()
    ct_R, ct_S = sk_blind3 * ct_R, sk_blind3 * M_p3
    assert ct_S.is_inf(), "equality test failed (should be O)"
    print("  [OK] equality test (ring)")

    # Inequality test
    P_neq = ECPoint.from_scalar(v) - ECPoint.from_scalar(v + 1)
    ct_R, ct_S = eg.encrypt(P_neq, Y_total)
    sk_blind = ec_gen_r()
    ct_R, ct_S = eg.multiplicative_mixnet_step(ct_R, ct_S, sk_blind)
    skR2 = eg2.x * ct_R; M_p2 = ct_S - skR2
    ct_R, ct_S = ec_gen_r() * ct_R, ec_gen_r() * M_p2
    # Note: using different blinds for R and S breaks the ciphertext structure,
    # but for inequality the S won't be O regardless
    skR3 = eg3.x * ct_R; M_p3 = ct_S - skR3
    assert not M_p3.is_inf(), "inequality test failed"
    print("  [OK] inequality test")

    # Pickle round-trip
    pt = ECPoint.from_scalar(123)
    data = pickle.dumps(pt)
    pt2 = pickle.loads(data)
    assert pt == pt2, "pickle failed"
    print("  [OK] pickle serialization")

    print("All tests passed.\n")


if __name__ == "__main__":
    _self_test()
