"""Shared helpers for COMP-4200 notebooks and tests."""

import os

# Apple Silicon: let operations that MPS does not support fall back to the CPU
# instead of crashing. Set at import time, before torch runs any MPS kernel.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.1.0"
