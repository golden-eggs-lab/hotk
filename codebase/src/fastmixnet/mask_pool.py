"""Offline re-randomization mask pool.

RefreshMixnet's fixed-base powmods (g^s, k_all^s) can be precomputed offline
since both bases are public/constant and s is a fresh random per pair. This
module exposes a thread-safe pool of such masks so that the online refresh
only pays two modular multiplications per pair.

Typical online path (after this pool is warmed up):
    c1_masks, c2_masks = pool.reserve(total_pairs)
    refresh_entries_inplace_with_masks(entries, p, c1_masks, c2_masks, ...)

Security notes:
    * Each worker MUST maintain its OWN pool; sharing masks across workers
      would let adversaries cross-link ciphertexts.
    * Precompute must use cryptographic randomness. We delegate sampling to
      GMP inside the Cython kernel (mpz_urandomm), seeded with os.urandom.
    * A mask is consumed at most once — reserve() atomically advances the
      offset so concurrent callers never see the same pair.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import seed_control
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)


def _fresh_seed() -> int:
    """Return a 31-bit cryptographic seed for the GMP RNG."""
    # precompute_mask_pool bumps seed+tid per thread, so the 31-bit window is
    # already narrowed when many threads are used. os.urandom is the right
    # entropy source here regardless of FEDTOPK_DETERMINISTIC overrides.
    seed = seed_control.next_seed("mask_pool", bits=31)
    if seed_control.configured_seed() is None:
        return int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF
    return seed & 0x7FFFFFFF


class MaskPool:
    """Thread-safe pool of (g^s, k_all^s) pairs bound to one worker's keys.

    The pool is append-only: precompute()/refill() add to the back, reserve()
    advances a read cursor. Storage is a pair of Python lists of gmpy2.mpz,
    which keeps the Cython kernel's pack step trivially cheap.
    """

    def __init__(self, p, g, k_all, *, num_threads: int = 4,
                 worker_id: Optional[int] = None) -> None:
        self.p = p
        self.g = g
        self.k_all = k_all
        self.num_threads = int(num_threads)
        self.worker_id = worker_id

        self._c1: List = []
        self._c2: List = []
        self._cursor: int = 0
        self._lock = threading.Lock()

        # Background refill state
        self._refill_thread: Optional[threading.Thread] = None
        self._refill_lock = threading.Lock()
        self._closed = False

        # Simple stats for diagnostics
        self._total_precomputed = 0
        self._total_consumed = 0
        self._cumulative_precompute_time = 0.0

    # ------------------------------------------------------------------
    # Precompute / refill
    # ------------------------------------------------------------------
    def precompute(self, n: int) -> float:
        """Synchronously append n masks to the pool. Returns elapsed seconds."""
        if n <= 0:
            return 0.0

        try:
            from fastmixnet.refreshmixnet_fast import precompute_mask_pool
        except ImportError as exc:
            raise RuntimeError(
                "precompute_mask_pool not available; "
                "rebuild the Cython extension (setup.py build_ext --inplace)"
            ) from exc

        t0 = time.time()
        c1_new, c2_new = precompute_mask_pool(
            self.p, self.g, self.k_all, int(n),
            seed=_fresh_seed(), num_threads=self.num_threads,
        )
        elapsed = time.time() - t0

        with self._lock:
            self._c1.extend(c1_new)
            self._c2.extend(c2_new)
            self._total_precomputed += len(c1_new)
            self._cumulative_precompute_time += elapsed

        log.debug(
            "[MaskPool:%s] precomputed %d masks in %.3fs "
            "(remaining=%d, cum=%.2fs)",
            self.worker_id, len(c1_new), elapsed,
            self.remaining, self._cumulative_precompute_time,
        )
        return elapsed

    def refill_async(self, n: int) -> None:
        """Kick off an asynchronous precompute if none is already running."""
        if n <= 0:
            return
        with self._refill_lock:
            if self._refill_thread is not None and self._refill_thread.is_alive():
                return
            t = threading.Thread(
                target=self._refill_worker, args=(int(n),),
                name=f"MaskPoolRefill-{self.worker_id}", daemon=True,
            )
            self._refill_thread = t
            t.start()

    def _refill_worker(self, n: int) -> None:
        try:
            self.precompute(n)
        except Exception as exc:  # pragma: no cover - background safety net
            log.warning(
                "[MaskPool:%s] background refill failed: %s",
                self.worker_id, exc,
            )

    def ensure_available(self, required: int, refill_chunk: Optional[int] = None) -> None:
        """Block until at least `required` masks are available.

        If the pool cannot cover the request, this synchronously precomputes
        max(required - remaining, refill_chunk) masks. Used as a safety net
        when the async refill hasn't caught up.
        """
        if required <= 0:
            return
        # Fast path
        if self.remaining >= required:
            return
        chunk = refill_chunk if refill_chunk is not None else required
        missing = max(required - self.remaining, chunk)
        self.precompute(missing)

    # ------------------------------------------------------------------
    # Reserve
    # ------------------------------------------------------------------
    def reserve(self, n: int) -> Tuple[List, List]:
        """Atomically reserve n masks. Raises RuntimeError if pool is empty.

        Returns slices of the internal lists. Callers must not mutate them;
        the slices are stable snapshots of the precomputed masks.
        """
        if n <= 0:
            return [], []

        with self._lock:
            start = self._cursor
            end = start + n
            have = len(self._c1) - start
            if have < n:
                raise RuntimeError(
                    f"MaskPool exhausted: need {n} masks, have {have}. "
                    f"Precompute more before calling reserve() "
                    f"(total_precomputed={self._total_precomputed})."
                )
            self._cursor = end
            self._total_consumed += n
            c1_slice = self._c1[start:end]
            c2_slice = self._c2[start:end]
        return c1_slice, c2_slice

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def remaining(self) -> int:
        with self._lock:
            return len(self._c1) - self._cursor

    @property
    def total_precomputed(self) -> int:
        return self._total_precomputed

    @property
    def total_consumed(self) -> int:
        return self._total_consumed

    def stats(self) -> dict:
        with self._lock:
            return {
                "worker_id": self.worker_id,
                "remaining": len(self._c1) - self._cursor,
                "total_precomputed": self._total_precomputed,
                "total_consumed": self._total_consumed,
                "cum_precompute_sec": self._cumulative_precompute_time,
            }

    def close(self) -> None:
        """Drop references so memory can be reclaimed. Idempotent."""
        with self._lock:
            self._c1 = []
            self._c2 = []
            self._cursor = 0
            self._closed = True
