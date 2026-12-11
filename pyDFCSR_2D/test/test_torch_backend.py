"""
The torch backend (torch_backend) against the numba path: the interpolation and integrand kernels
on random queries, and whole wake meshes of the golden case with and without the x' refinement.
Skipped when torch is not installed.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'golden'))


def _run(extra_integ, backend):
    import make_golden_2d
    return make_golden_2d.run_case({}, {'backend': backend}, extra_integ=extra_integ)


@pytest.mark.parametrize('integ', [{}, {'near_adapt': True, 'near_adapt_x': True, 'xbins': 40}])
def test_torch_wakes_match_numba(integ):
    """Whole runs: every kick's mesh to 1e-8 of its largest value. Each mesh alone agrees to ~1e-13
    (same state, summation order differs); the kicks feed back into the beam, and the integrand's
    +- d rho/dx cancellation amplifies the round-off of the later kicks."""
    a, b = _run(integ, 'numba'), _run(integ, 'torch')
    assert int(a['nkicks']) == int(b['nkicks'])
    # with the x' refinement, columns at the selection threshold are decided by round-off (a tie,
    # bounded by x_adapt_tol = 1e-3 of the region's sum); measured 4e-7 on x86 Linux, < 1e-8 on ARM
    tol = 1e-5 if integ.get('near_adapt_x') else 1e-8
    for i in range(int(a['nkicks'])):
        for k in ('dE', 'xk'):
            ref = a[f'{k}_{i}']
            assert np.abs(b[f'{k}_{i}'] - ref).max() <= tol * np.abs(ref).max(), (k, i)
    assert np.allclose(a['beam'], b['beam'], rtol=0, atol=1e-10 if tol == 1e-8 else 1e-8)


def test_interp_and_integrand_kernels():
    """torch_backend.interp/integrand against interp3D and integrand_kernel on one golden state."""
    import contextlib
    import io
    import tempfile
    import make_golden_2d
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.history import History, Orbit
    from pyDFCSR_2D.torch_backend.interp import comoving_fields
    from pyDFCSR_2D.torch_backend.integrand import integrand
    with tempfile.TemporaryDirectory() as tmp:
        sim = CSR2D(input_file=make_golden_2d.config(tmp, None, None, None))
        with contextlib.redirect_stdout(io.StringIO()):
            sim.run()
    tr = sim.DF_tracker
    rng = np.random.default_rng(3)
    n = 20000
    t = sim.beam.position
    tq = rng.uniform(tr.t_arr[0] - 0.01, t, n)
    zq = rng.normal(tr.z_bar_arr[-1], 4 * tr.sigma_z_arr[-1], n)
    xq = rng.normal(0.0, 5 * tr.sigma_xi_arr[-1], n) + np.polyval(tr.poly_coeffs_interp[-1], zq)
    ref = sim._comoving_fields(xq, zq, tq)
    H = History.from_tracker(tr, 'cpu')
    got = comoving_fields(H, *(torch.as_tensor(v) for v in (xq, zq, tq)))
    for r, g in zip(ref, got):
        assert np.abs(g.numpy() - r).max() <= 1e-12 * np.abs(r).max()
    # integrand at one observer
    s, x = t + 0.3 * tr.sigma_z_arr[-1], 0.5 * tr.sigma_xi_arr[-1]
    sp = rng.uniform(t - 0.2, t + 1e-4, n)
    xp = rng.normal(x, 5 * tr.sigma_xi_arr[-1], n)
    gz, gx = sim.get_CSR_integrand(s=s, x=x, t=t, sp=sp, xp=xp)
    orbit = Orbit.from_lattice(sim.lattice, 'cpu')
    vx = sim._comoving_fields(np.array([x]), np.array([s - t]), np.array([t]))[3][0]
    vec = orbit.vectors(torch.tensor([s], dtype=torch.float64))
    obs = [torch.full((n,), float(v)) for v in (s, x, vx)] + [v.expand(n) for v in vec]
    tz, tx = integrand(H, orbit, obs, torch.as_tensor(xp), torch.as_tensor(sp), t, None, False)
    # per point the integrand is a difference of terms up to ~1e7 x larger than itself (the
    # +- d rho/dx cancellation at random points), so the fields' round-off (1e-15) shows up at up to
    # ~1e-8 of the integrand; a wrong formula would be O(1)
    assert np.abs(tz.numpy() - gz).max() <= 1e-6 * np.abs(gz).max()
    assert np.abs(tx.numpy() - gx).max() <= 1e-6 * np.abs(gx).max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('compile', [False, True])
def test_cuda_wakes_match_numba(compile):
    """The golden run on the GPU (plain and torch.compile'd integrand) against numba."""
    import shutil
    if compile and not (os.environ.get('CC') or shutil.which('gcc') or shutil.which('cc')):
        pytest.skip('torch.compile needs a C compiler (set CC)')
    import make_golden_2d
    a = make_golden_2d.run_case({}, {'backend': 'numba'})
    b = make_golden_2d.run_case({}, {'backend': 'torch', 'device': 'cuda', 'torch_compile': compile})
    for i in range(int(a['nkicks'])):
        for k in ('dE', 'xk'):
            ref = a[f'{k}_{i}']
            assert np.abs(b[f'{k}_{i}'] - ref).max() <= 1e-8 * np.abs(ref).max(), (k, i)


def test_torch_band_solver_reproduces_the_layout():
    """torch_backend.bands_t and the batched near-adapt construction (near_adapt_t) in the batched
    layout (quantile frame, near_adapt + x' refinement): the same node counts at every point, nodes
    and band edges to round-off (CPU device here)."""
    import contextlib
    import io
    import tempfile
    import make_golden_2d
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.bands_t import BandSolver
    with tempfile.TemporaryDirectory() as tmp:
        f = make_golden_2d.config(tmp, dict(frame='quantile', zbins=128, smoothing_sigma_z=1.5),
                                  dict(mesh_mode='charge'), dict(near_adapt=True, near_adapt_x=True))
        with contextlib.redirect_stdout(io.StringIO()):
            sim = CSR2D(input_file=f)
            sim.run(stop_time=0.33)
    sim.get_CSR_mesh()
    n = sim.CSR_params.xbins * sim.CSR_params.zbins
    s = sim.beam.position + np.asarray(sim.CSR_zmesh)[:n]
    x = np.asarray(sim.CSR_xmesh)[:n]
    a = sim.wake_layouts(s, x)
    from pyDFCSR_2D.torch_backend.near_adapt_t import near_adapt_batch
    import torch
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        sim._band_solver = BandSolver(sim, dev).solve
        sim._near_adapt_batch = lambda reqs: near_adapt_batch(sim, reqs, dev)     # all points' near-adapt at once
        try:
            b = sim.wake_layouts(s, x)
        finally:
            sim._band_solver = None
            sim._near_adapt_batch = None
        _same_layouts(a, b)


def _same_layouts(a, b):
    for la, lb in zip(a, b):
        assert len(la['regions']) == len(lb['regions'])
        for ra, rb in zip(la['regions'], lb['regions']):
            assert ra['sp'].shape == rb['sp'].shape
            scale = max(np.abs(ra['sp']).max(), 1e-300)
            assert np.abs(ra['sp'] - rb['sp']).max() <= 1e-10 * scale
            for (alo, ahi), (blo, bhi) in zip(ra['bands'], rb['bands']):
                scale = max(np.abs(alo).max(), np.abs(ahi).max(), 1e-300)     # dead bands have zero width
                assert np.abs(alo - blo).max() <= 1e-10 * scale and np.abs(ahi - bhi).max() <= 1e-10 * scale


@pytest.mark.parametrize('frame', ['rms', 'quantile', 'peak'])
def test_device_deposit_matches_numpy(frame):
    """torch_backend.deposit_device.get_DF_device (CSR_computation.torch_deposit) against the numpy
    get_DF: the tracker's fields and frame to round-off, the window identical (CPU device here)."""
    import copy
    from pyDFCSR_2D.deposit_smooth import DF_tracker_comoving
    from pyDFCSR_2D.torch_backend.deposit_device import get_DF_device
    rng = np.random.default_rng(2)
    z = np.r_[rng.normal(0, 30e-6, 20000), rng.normal(10e-6, 2e-6, 20000)]
    x = 1e-5 * rng.normal(size=z.size) + 0.3 * z
    px = 1e-5 * rng.normal(size=z.size) + 2 * x
    kw = dict(xbins=64, zbins=300, smoothing_sigma=2.0, velocity_threshold=1000, curvature=True, frame=frame)
    if frame == 'peak':
        kw['smoothing_res_fwhm'] = 0.1
    if frame == 'quantile':
        kw['smoothing_adaptive'] = True
    a = DF_tracker_comoving(kw)
    b = copy.deepcopy(a)
    a.get_DF(x=x, z=z, px=px, t=0.0)
    get_DF_device(b, x, z, px, 0.0, 'cpu')
    for k in ('density', 'density_u', 'density_w', 'vx', 'vx_u'):
        assert np.abs(getattr(a, k) - getattr(b, k)).max() <= 1e-10 * np.abs(getattr(a, k)).max(), k
    for k in ('z_bar', 'sigma_xi', 'sigma_z', 'curv_c2', 'curv_c3'):
        assert abs(getattr(a, k) - getattr(b, k)) <= 1e-10 * abs(getattr(a, k)) + 1e-30, k
    if frame != 'rms':
        assert a.window == b.window and a.sz_used == b.sz_used
        assert abs(a.res_z - b.res_z) <= 1e-12 * a.res_z


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
def test_cuda_runs_are_bit_reproducible():
    """Two identical GPU runs (torch backend, device deposit, GPU bands, x' refinement): bit-identical
    with CSR_computation.torch_deterministic (the default). Without it, atomic adds in varying order
    differed at round-off from the first kick and by ~6e-6 once a refinement choice flipped."""
    import make_golden_2d
    dep = {'frame': 'quantile', 'zbins': 128, 'smoothing_sigma_z': 1.5}
    csr = {'backend': 'torch', 'device': 'cuda', 'torch_bands': True, 'torch_deposit': True,
           'mesh_mode': 'charge', 'mesh_x_quantile': 0.01, 'mesh_z_quantile': 0.001}
    integ = {'near_adapt': True, 'near_adapt_x': True}
    a, b = (make_golden_2d.run_case(dep, csr, extra_integ=integ) for _ in range(2))
    assert [k for k in a if not np.array_equal(a[k], b[k])] == []


def test_take_gradient_matches_indexing():
    """gather.take: the same values as table[idx], and the same gradients to round-off, for tiny,
    small and large tables with heavily duplicated indices; repeated backward passes bit-identical."""
    import torch
    from pyDFCSR_2D.torch_backend.gather import take
    g = torch.Generator().manual_seed(1)
    for n, lo, hi, cols in ((2, 0, 2, ()), (5, 0, 5, ()), (2040, 700, 730, (6,)), (2040, 0, 2040, (2,))):
        T = torch.randn(n, *cols, generator=g, dtype=torch.float64, requires_grad=True)
        u = torch.rand(20000, generator=g) ** 6                       # heavy duplication
        idx = (lo + (u * (hi - lo)).long()).clamp(max=n - 1)
        w = torch.randn(20000, *cols, generator=g, dtype=torch.float64)
        ref, = torch.autograd.grad((T[idx] * w).sum(), T)
        y = take(T, idx)
        assert torch.equal(y, T[idx])
        got = [torch.autograd.grad((take(T, idx) * w).sum(), T)[0] for _ in range(3)]
        assert torch.allclose(got[0], ref, rtol=1e-12, atol=1e-12)
        assert all(torch.equal(got[0], x) for x in got[1:])
