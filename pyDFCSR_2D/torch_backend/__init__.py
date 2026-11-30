"""
PyTorch backend of the 2D CSR wake (branch gpu_diff): the same quadrature as the numba path, with
the integrand evaluation batched over all wake-mesh points on a device (CPU or CUDA), float64
throughout. The node layout (s' regions, x' bands, refinement decisions) stays the numpy code's
(WakeMixin.wake_layout); only the values are computed here, so they can later carry gradients.

Selected by CSR_computation.backend: torch (device: CSR_computation.device). Importing
pyDFCSR_2D does not import torch; this package is imported only when the backend is used.
"""
import os

# deterministic cuBLAS (the fits' matrix products) needs this set before CUDA initialises cuBLAS;
# deterministic() below switches torch's deterministic algorithms on (CSR_computation.torch_deterministic)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def deterministic(on=True):
    """
    Bit-reproducible GPU runs: torch's deterministic algorithms (scatter/index_add without atomics in
    varying order). Without them, two identical runs differed at round-off from the first kick and,
    once round-off flipped a discrete choice (x' refinement, history thinning), by up to 6e-6 of the
    wake on the golden case and 4e-4 in the BC20 energy loss (progress_gpu.md §16). Costs ~10%.
    """
    import torch
    torch.use_deterministic_algorithms(bool(on))
