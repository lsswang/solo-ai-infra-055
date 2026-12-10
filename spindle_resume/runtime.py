"""Single-threaded numeric runtime.

Bitwise-identical resume demands that floating-point reductions execute in the
same order on every run.  BLAS libraries may change summation order when they
split a matrix multiply across threads, so we force all maths libraries onto a
single thread *before numpy is imported*.  The environment is only touched for
variables the user has not already set.
"""

from __future__ import annotations

import os

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def ensure_single_thread() -> None:
    """Pin numeric libraries to one thread (idempotent)."""
    for var in _THREAD_VARS:
        os.environ.setdefault(var, "1")


# Import-time pin.  ``config`` and ``model`` import numpy only after this module
# has been imported, so the pin always lands before the BLAS runtime initialises.
ensure_single_thread()
