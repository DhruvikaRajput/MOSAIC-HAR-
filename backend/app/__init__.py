"""OPPORTUNITY++ Activity Recognition Studio backend package."""

import os

# Prevent OpenBLAS/MKL thread pool over-allocation on Windows systems with tight paging limits.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
