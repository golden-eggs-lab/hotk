"""
Centralized debug / assertion flags for FedTopK.

Master switch:
    FEDTOPK_DEBUG=1   — turns on ALL debug checks (comparator, sort oracle,
                         expected-answer verification, etc.)
    FEDTOPK_DEBUG=0   — (default) production mode; only critical protocol
                         assertions remain active.

Individual overrides (checked ONLY when the master switch is OFF):
    FEDTOPK_DEBUG_COMPARATOR=1
    FEDTOPK_DEBUG_SORT_ORACLE=1
    FEDTOPK_ASSERT_EXPECTED=1
"""

import os

_master = os.environ.get("FEDTOPK_DEBUG", "0") == "1"

DEBUG_COMPARATOR   = _master or os.environ.get("FEDTOPK_DEBUG_COMPARATOR", "0") == "1"
DEBUG_SORT_ORACLE  = _master or os.environ.get("FEDTOPK_DEBUG_SORT_ORACLE", "0") == "1"
ASSERT_EXPECTED    = _master or os.environ.get("FEDTOPK_ASSERT_EXPECTED", "0") == "1"
