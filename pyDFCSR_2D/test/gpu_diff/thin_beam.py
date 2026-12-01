"""
The thin-beam deficit of the 2D steady-state wake (progress_gpu.md 17): <W>_exit of the
dipole_physics.py case against the analytic steady state, with the numba CSR2D (CPU), one variant per
process. Variants change one thing at a time from the mid preset:

  base     mid preset (deposition 150 x 300, x' 100, near/far s' 200/200, mesh 12 x 40)
  ibp      CSR_integration.ibp: the longitudinal main term integrated by parts (no ±drho/dx cancellation)
  x4       4x the x' nodes (400)
  u2       2x the deposition u bins (300)
  s2       2x the s' nodes (near and far 400)
  smooth1  smoothing_sigma 1.5 instead of 3 bins

    python thin_beam.py <variant> [--sigx 1e-6] [--n 200000]
Appends to benchmark_results/gpu_diff/thin_beam.txt.
"""
import contextlib
import io
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dipole_physics as D  # noqa: E402

VARIANTS = {
    'base': {},
    'ibp': {'CSR_integration': {'ibp': True}},
    'x4': {'CSR_integration': {'xbins': 400}},
    'u2': {'particle_deposition': {'xbins': 300}},
    's2': {'CSR_integration': {'zbins': 400, 'far_zbins': 400}},
    'smooth1': {'particle_deposition': {'smoothing_sigma': 1.5}},
    'ibp_u2': {'CSR_integration': {'ibp': True}, 'particle_deposition': {'xbins': 300}},
    'ibp_smooth1': {'CSR_integration': {'ibp': True}, 'particle_deposition': {'smoothing_sigma': 1.5}},
    'u4': {'particle_deposition': {'xbins': 600}},
    'u2s': {'particle_deposition': {'xbins': 300, 'smoothing_sigma': 6.0}},
    'u4s': {'particle_deposition': {'xbins': 600, 'smoothing_sigma': 12.0}},
    # the near region at the observer (sizes in sigma_xi), with ibp so the u-resolution noise is out
    'ibp_nc4': {'CSR_integration': {'ibp': True, 'near_cell': 0.0625}},
    'ibp_ng4': {'CSR_integration': {'ibp': True, 'near_grade': 0.0125}},
    'ibp_np2': {'CSR_integration': {'ibp': True, 'near_patch': 10.0}},
    'ibp_np05': {'CSR_integration': {'ibp': True, 'near_patch': 2.5}},
}


def mean_wake(sim):
    """<W> [MeV/m] of the last kick's mesh at the particles (the kick's own bilinear lookup)."""
    from scipy.interpolate import RegularGridInterpolator
    b = sim.beam
    sh = sim._mesh_ridge(b.z)
    xt = b.x_transform if sh is None else b.x_transform - sh
    f = RegularGridInterpolator((sim.CSR_xrange_transformed, sim.CSR_zrange), sim.dE_dct,
                                fill_value=0.0, bounds_error=False)
    return float(f(np.array([xt, b.z]).T).mean())


def main():
    import torch
    from bmadx import Particle
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.beam_param import BeamFromParams
    var = sys.argv[1]
    if '--q' in sys.argv:
        D.Q = float(sys.argv[sys.argv.index('--q') + 1])
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 200000
    eps = float(sys.argv[sys.argv.index('--eps') + 1]) if '--eps' in sys.argv else D.EPSX
    gen = BeamFromParams(n, eps_x=eps, beta_x=D.SIGX ** 2 / eps, eps_y=D.EPSX, beta_y=10.0,
                         sigma_z=D.SIGZ, sigma_pz=float(sys.argv[sys.argv.index('--spz') + 1]) if '--spz' in sys.argv else 1e-5,
                         device='cpu')
    with torch.no_grad():
        c = gen.beam().numpy()
    W_an = D.steady_wake(D.R0, D.SIGZ, D.Q / 1.602176634e-19)
    with tempfile.TemporaryDirectory() as tmp:
        f = D.config(tmp, n, 'mid')['2d']
        cfg = yaml.safe_load(open(f))
        for blk, kv in VARIANTS[var].items():
            cfg[blk].update(kv)
        yaml.safe_dump(cfg, open(f, 'w'))
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            sim = CSR2D(input_file=f)
            p = sim.beam.particle
            sim.beam.particle = Particle(*c, p.s, p.p0c, p.mc2)
            sim.beam.update_status()
            sim.run()
        W = mean_wake(sim)
        tr = sim.DF_tracker
        b = sim.beam
        diag = (f'clip_max {tr.clip_max:.2e}, final sigma_xi {float(tr.sigma_xi) * 1e6:.3g} um, '
                f'rms x {np.std(b.x) * 1e6:.3g} um, rms x_transform {np.std(b.x_transform) * 1e6:.3g} um')
    msg = (f'  {time.strftime("%H:%M")} sigma_x {D.SIGX * 1e6:g} um, beta_x {D.SIGX ** 2 / eps:g} m, {var:8s}: <W>_exit = {W:.6g} MeV/m = '
           f'{W / W_an:.4f} x analytic   ({time.time() - t0:.0f} s, N = {n}, Q = {D.Q * 1e9:g} nC, sigma_pz {gen.params["sigma_pz"].item():g}; {diag})')
    print(msg, flush=True)
    with open(os.path.join(D.OUT, 'thin_beam.txt'), 'a') as fh:
        fh.write(msg + '\n')


if __name__ == '__main__':
    main()
