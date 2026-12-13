"""Shared test setup.

On macOS, PyTorch and LightGBM each bundle their own OpenMP library. If PyTorch is
imported first and LightGBM later in the same process (which happens when the whole
test suite runs), the process can crash with a segmentation fault. Importing
LightGBM first avoids the conflict.
"""

try:
    import lightgbm  # noqa: F401
except ImportError:  # LightGBM is optional for tests that do not need it
    pass
