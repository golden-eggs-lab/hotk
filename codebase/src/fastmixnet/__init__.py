"""Fast mixnet accelerators (Cython + OpenMP).

This package exposes optional speed paths for RefreshMixnet and
MultiplicativeMixnetBatch. If the compiled extensions are unavailable,
imports gracefully fall back to Python implementations.
"""

# RefreshMixnet accelerator
try:  # pragma: no cover - optional extension
    from .refreshmixnet_fast import refresh_entries_inplace  # type: ignore
    _FAST_REFRESH_AVAILABLE = True
except Exception:  # pragma: no cover
    refresh_entries_inplace = None  # type: ignore
    _FAST_REFRESH_AVAILABLE = False

# Offline rerandomization mask pool (same extension as refresh)
try:  # pragma: no cover - optional extension
    from .refreshmixnet_fast import (  # type: ignore
        precompute_mask_pool,
        refresh_entries_inplace_with_masks,
    )
    _MASK_POOL_AVAILABLE = True
except Exception:  # pragma: no cover
    precompute_mask_pool = None  # type: ignore
    refresh_entries_inplace_with_masks = None  # type: ignore
    _MASK_POOL_AVAILABLE = False

# Pool wrapper (pure-Python, always importable as long as extension loaded)
try:  # pragma: no cover - optional extension
    from .mask_pool import MaskPool  # type: ignore
except Exception:  # pragma: no cover
    MaskPool = None  # type: ignore

# MultiplicativeMixnetBatch accelerator
try:  # pragma: no cover - optional extension
    from .mmb_fast import multiplicative_mixnet_batch as mmb_batch_fast  # type: ignore
    _FAST_MMB_AVAILABLE = True
except Exception:  # pragma: no cover
    mmb_batch_fast = None  # type: ignore
    _FAST_MMB_AVAILABLE = False

# EC mask-apply accelerator
try:  # pragma: no cover - optional extension
    from .ec_fast import refresh_entries_ec_with_masks  # type: ignore
    _FAST_EC_AVAILABLE = True
except Exception:  # pragma: no cover
    refresh_entries_ec_with_masks = None  # type: ignore
    _FAST_EC_AVAILABLE = False

# EC MultiplicativeMixnetBatch accelerator (nogil + OpenMP, 5-7x speedup)
try:  # pragma: no cover - optional extension
    from .mmb_fast_ec import mmb_step_batch_ec as ec_mmb_batch_fast  # type: ignore
    _FAST_EC_MMB_AVAILABLE = True
except Exception:  # pragma: no cover
    ec_mmb_batch_fast = None  # type: ignore
    _FAST_EC_MMB_AVAILABLE = False


def is_fast_available():
    """Return True if the RefreshMixnet Cython extension is importable."""
    return _FAST_REFRESH_AVAILABLE


def is_mmb_fast_available():
    """Return True if the MMB Cython extension is importable."""
    return _FAST_MMB_AVAILABLE


def is_mask_pool_available():
    """Return True if the offline mask pool Cython kernels are importable."""
    return _MASK_POOL_AVAILABLE


def is_ec_fast_available():
    """Return True if the EC batch-add extension is importable."""
    return _FAST_EC_AVAILABLE


def is_ec_mmb_fast_available():
    """Return True if the EC MMB Cython extension is importable."""
    return _FAST_EC_MMB_AVAILABLE
