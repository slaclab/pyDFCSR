"""
Physics check of the CSR gradients: one long dipole, a thin Gaussian beam, where steady-state 1D CSR
gives the gradients in closed form, independent of the code.

Steady state (L >> L_f = (24 R^2 sigma_z)^(1/3)), Gaussian bunch, sigma_x << sigma_z (R/sigma_z)^(1/3):

    <W> = -(2 N r_e mc^2) / (3^(1/3) R^(2/3)) <int_0^inf u^(-1/3) lambda'(z - u) du>  ~  R^(-2/3) sigma_z^(-4/3)

so for the wake at the bend exit, with R = L/theta at fixed L:

    d ln<W> / d ln sigma_z = -4/3,   d ln<W> / d ln theta = +2/3,   d ln<W> / d ln sigma_x = 0 (thin beam).

Three numbers per parameter:
  AD    the autodiff gradient of CSR2DDiff / CSR1DDiff (structure frozen at the nominal run),
  scan  central difference of independent forward runs at p (1 +- h), each deciding its own structure
        (frames, layout, refinement, bins), i.e. the derivative of what the production code computes,
  exact the analytic slope (wake at the exit only; the total energy loss has the entrance transient).
Observables: <W>_exit (the last kick's wake averaged over the particles, MeV/m) and the total <dE> (keV).

The beam is BeamFromParams (sigma_z, beta_x for sigma_x at eps_x = 1 pm, theta of the bend). R = 10 m,
L = 2 m = 4 L_f, 0.1 nC at 5 GeV so that the beam barely changes in the bend (R56 sigma_delta and
R51 x, R52 x' are below 1% of sigma_z).

    python dipole_physics.py [N] [--device cuda] [--h 0.05] [--sigx 3.2e-6] [--only 2d|1d] [--tag name]
Appends to benchmark_results/gpu_diff/dipole_physics.txt, writes dipole_physics_<tag>.npz.
"""
import contextlib
import io
import math
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'benchmark_results', 'gpu_diff')


def opt(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


DEVICE = opt('--device', 'cpu')
H = opt('--h', 0.05, float)
SIGX = opt('--sigx', 3.2e-6, float)           # rms x [m] at eps_x = 1 pm: beta_x = SIGX^2 / eps
ONLY = opt('--only', None)
TAG = opt('--tag', 'nominal')
RES = opt('--res', 'coarse')
NFL = opt('--nfl', 1.0, float)
# (deposition x, z bins), (integration x', near s', far s' bins), (wake mesh x, z)
PRESETS = {'coarse': ((100, 150), (60, 100, 100), (8, 24)),
           'mid': ((150, 300), (100, 200, 200), (12, 40)),
           'fine': ((200, 600), (200, 400, 400), (16, 60))}
R0, LB, SIGZ, Q, P0 = 10.0, 2.0, 50e-6, 0.1e-9, 5e9
THETA0 = LB / R0
EPSX = 1e-12
RE_MC2 = 2.8179403262e-15 * 510998.95        # r_e m c^2 [eV m]
_trapz = getattr(np, "trapezoid", None) or np.trapz


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    print(msg, flush=True)
    with open(os.path.join(OUT, 'dipole_physics.txt'), 'a') as fh:
        fh.write(msg + '\n')


def config(tmp, n, res=None):
    (dx, dz), (ix, iz, ifz), (mx, mz) = PRESETS[res or RES]
    lat = {'step_size': 0.1,
           'D0': {'type': 'drift', 'L': 0.2, 'nsep': 1},
           'B': {'type': 'dipole', 'L': LB, 'angle': THETA0, 'E1': 0.0, 'E2': 0.0, 'nsep': 1}}
    lf = os.path.join(tmp, 'lat.yaml')
    yaml.safe_dump(lat, open(lf, 'w'), sort_keys=False)
    beam = {'n_particle': int(n), 'species': 'electron', 'random': {'type': 'hammersley'},
            'start': {'type': 'time', 'tstart': {'value': 0, 'units': 'sec'}},
            'total_charge': {'value': Q * 1e9, 'units': 'nC'},
            'pz_dist': {'type': 'gaussian', 'avg_pz': {'value': P0 / 1e9, 'units': 'GeV/c'},
                        'sigma_pz': {'value': 50.0, 'units': 'keV/c'}}}
    for d in ('x', 'y', 'z'):
        beam[f'{d}_dist'] = {'type': 'gaussian', f'sigma_{d}': {'value': 10.0, 'units': 'um'}}
    for d in ('px', 'py'):
        beam[f'{d}_dist'] = {'type': 'gaussian', f'sigma_{d}': {'value': 1.0, 'units': 'keV/c'}}
    bf = os.path.join(tmp, 'beam.yaml')
    yaml.safe_dump(beam, open(bf, 'w'))
    cfg = {
        'input_beam': {'style': 'distgen', 'distgen_input_file': bf},
        'input_lattice': {'lattice_input_file': lf},
        'particle_deposition': {'method': 'bspline_comoving', 'xbins': dx, 'zbins': dz, 'xlim': 5, 'zlim': 5,
                                'smoothing_sigma': 3.0, 'poly_degree': 1, 'velocity_threhold': 1000,
                                'vx_model': 'affine'},
        'CSR_integration': {'n_formation_length': NFL, 'xbins': ix, 'zbins': iz, 'far_zbins': ifz,
                            'drift_cutoff': 0.0, 'prehistory': 2.0},
        'CSR_computation': {'compute_CSR': 1, 'apply_CSR': 1, 'transverse_on': 1, 'xbins': mx, 'zbins': mz,
                            'xlim': 4, 'zlim': 4, 'write_beam': None, 'write_wakes': False, 'workdir': tmp,
                            'torch_chunk': 1 << 19},
        'step_control': {'mode': 'auto', 'kick_interval': 'midpoint', 'n_sub': 400},
    }
    f = os.path.join(tmp, 'cfg.yaml')
    yaml.safe_dump(cfg, open(f, 'w'))
    cfg['CSR_1D'] = {'kick_interp': 'linear', 'bin_mode': 'peak', 'bins_per_fwhm': 20}
    f1 = os.path.join(tmp, 'cfg1d.yaml')
    yaml.safe_dump(cfg, open(f1, 'w'))
    return {'2d': f, '1d': f1}


def steady_wake(R, sigz, n_e):
    """The analytic steady-state <W> [MeV/m] of a Gaussian bunch (sign: energy gain)."""
    z = np.linspace(-8, 8, 4001) * sigz
    lam = np.exp(-0.5 * (z / sigz) ** 2) / (math.sqrt(2 * math.pi) * sigz)
    t = np.linspace(0, (16 * sigz) ** (1 / 3), 4001)            # u = t^3, du u^(-1/3) = 3 t dt
    u = t ** 3
    I = np.empty_like(z)
    for i, zi in enumerate(z):
        w = zi - u
        dl = -(w / sigz ** 2) * np.exp(-0.5 * (w / sigz) ** 2) / (math.sqrt(2 * math.pi) * sigz)
        I[i] = _trapz(3 * t * dl, t)
    W = -2 * n_e * RE_MC2 / (3 ** (1 / 3) * R ** (2 / 3)) * I
    return float(_trapz(lam * W, z)) / 1e6


def observables_2d(d, c):
    import torch
    rec = d.structure[-1]
    _, _, xr, zr, slope, ridge = rec['mesh']
    dE, xk = d.t_wakes
    tp1 = d._apply_torch_kick(d.tp, dE, xk, 1.0, slope, ridge, xr, zr)
    E0 = d.beam.init_energy
    W = (tp1.pz - d.tp.pz).mean() * E0 / 1e6                                  # MeV/m
    dEt = (d.tp.pz.mean() - c[5].mean()) * E0 / 1e3                            # keV
    return W, dEt, torch.tensor(rec['t'])


def observables_1d(d, c):
    import torch
    from pyDFCSR_2D.torch_backend.csr1d_diff import _interp_uniform
    Wt, rec = d.t_wake
    W = _interp_uniform(d.tp.z, rec['S0'], rec['ds'], Wt, clamp=True).mean() / 1e6
    dEt = (d.tp.pz.mean() - c[5].mean()) * d.beam.init_energy / 1e3
    return W, dEt, torch.tensor(float(d.beam.position))


def main():
    import torch
    from pyDFCSR_2D.torch_backend.beam_param import BeamFromParams
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    from pyDFCSR_2D.torch_backend.csr1d_diff import CSR1DDiff
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    for name in ('--device', '--h', '--sigx', '--only', '--tag', '--res', '--nfl', '--conv-res'):
        if name in sys.argv:
            args.remove(sys.argv[sys.argv.index(name) + 1])
    n = int(args[0]) if args else 200000
    n_e = Q / 1.602176634e-19
    W_an = steady_wake(R0, SIGZ, n_e)
    lf = (24 * R0 ** 2 * SIGZ) ** (1 / 3)
    log(f'\n=== dipole physics check [{TAG}] {time.strftime("%Y-%m-%d %H:%M")}: N = {n}, device {DEVICE}, '
        f'R = {R0} m, L = {LB} m = {LB / lf:.1f} L_f, sigma_z = {SIGZ * 1e6:g} um, sigma_x = {SIGX * 1e6:g} um, '
        f'Q = {Q * 1e9:g} nC, scan h = {H:g}, resolution {RES} {PRESETS[RES]}, n_fl {NFL:g}')
    log(f'  analytic steady-state <W> = {W_an:.6g} MeV/m (Derbenev sigma_x limit {SIGZ * (R0 / SIGZ) ** (1 / 3) * 1e3:.2f} mm)')
    gen = BeamFromParams(n, eps_x=EPSX, beta_x=SIGX ** 2 / EPSX, eps_y=EPSX, beta_y=10.0, sigma_z=SIGZ,
                         sigma_pz=1e-5, device=DEVICE)
    nominal = dict(sigma_z=SIGZ, theta=THETA0, beta_x=SIGX ** 2 / EPSX)
    exact = dict(sigma_z=-4 / 3, theta=2 / 3, beta_x=0.0)          # d ln<W>/d ln p (beta_x: sigma_x^2)
    res = {}
    if '--conv' in sys.argv:                 # forward only, 2D at every preset, 1D once
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            for res in (opt('--conv-res', ','.join(PRESETS)).split(',')):
                for model, cls, obs in (('2d', CSR2DDiff, observables_2d), ('1d', CSR1DDiff, observables_1d)):
                    if model == '1d' and (res != 'coarse' or '--no1d' in sys.argv):
                        continue
                    files = config(tmp, n, res)
                    c = gen.beam()
                    t0 = time.time()
                    with contextlib.redirect_stdout(io.StringIO()):
                        d = cls(input_file=files[model], coords=c, device=DEVICE)
                        d.run()
                    W, dEt, s_obs = obs(d, c)
                    log(f'  [conv {model} {res}] {time.time() - t0:.0f} s, {len(d.structure)} kicks: <W>_exit = {float(W):.6g} MeV/m '
                        f'({float(W) / W_an:.4f} x analytic), <dE> = {float(dEt):.6g} keV')
        return
    with tempfile.TemporaryDirectory() as tmp:
        files = config(tmp, n)
        models = [('2d', CSR2DDiff, observables_2d), ('1d', CSR1DDiff, observables_1d)]
        for model, cls, obs in models:
            if ONLY and model != ONLY:
                continue

            def run(vals, grad, structure=None):
                p = {k: torch.tensor(v, dtype=torch.float64, device=DEVICE, requires_grad=grad) for k, v in vals.items()}
                c = gen.beam({'sigma_z': p['sigma_z'], 'beta_x': p['beta_x']})
                with contextlib.redirect_stdout(io.StringIO()):
                    d = cls(input_file=files[model], coords=c, params={('B', 'angle'): p['theta']}, device=DEVICE,
                            checkpoint=grad, structure=structure)
                    d.run()
                return p, obs(d, c), d
            t0 = time.time()
            p, (W, dEt, s_obs), d0 = run(nominal, True)
            record = d0.record
            del d0
            t1 = time.time()
            keys = list(nominal)
            gW = torch.autograd.grad(W, [p[k] for k in keys], retain_graph=True)
            gE = torch.autograd.grad(dEt, [p[k] for k in keys])
            t2 = time.time()
            W0, E0 = float(W), float(dEt)
            log(f'  [{model}] forward {t1 - t0:.0f} s, backward {t2 - t1:.0f} s; <W>_exit at s = {float(s_obs):.3f} m: '
                f'{W0:.6g} MeV/m ({W0 / W_an:.4f} x analytic), total <dE> = {E0:.6g} keV')
            log(f'  [{model}] d ln O / d ln p      AD (frozen)   FD replayed   scan (free)   AD/scan-1    exact')
            r = dict(W=W0, dE=E0, s=float(s_obs))
            for i, k in enumerate(keys):
                ad_W = float(gW[i]) * nominal[k] / W0
                ad_E = float(gE[i]) * nominal[k] / E0
                o = {}
                with torch.no_grad():
                    for sgn in (-1, 1):
                        _, (Ws, Es, _), _ = run(dict(nominal, **{k: nominal[k] * (1 + sgn * H)}), False)
                        o[sgn] = (float(Ws), float(Es))
                    for sgn in (-1, 1):                     # the same, structure replayed (= AD's derivative)
                        _, (Ws, Es, _), _ = run(dict(nominal, **{k: nominal[k] * (1 + sgn * 1e-4)}), False, record)
                        o[2 * sgn] = (float(Ws), float(Es))
                dl = math.log(1 + H) - math.log(1 - H)
                dr = math.log(1 + 1e-4) - math.log(1 - 1e-4)
                rp_W = math.log(o[2][0] / o[-2][0]) / dr
                rp_E = math.log(o[2][1] / o[-2][1]) / dr
                sc_W = (math.log(o[1][0] / o[-1][0])) / dl
                sc_E = (math.log(o[1][1] / o[-1][1])) / dl
                lab = {'sigma_z': 'sigma_z', 'theta': 'theta', 'beta_x': 'beta_x (=sx^2)'}[k]
                log(f'  [{model}]   <W>_exit, {lab:15s} {ad_W:+.5f}     {rp_W:+.5f}     {sc_W:+.5f}     {ad_W / sc_W - 1 if sc_W else float("nan"):+.1e}     {exact[k]:+.5f}')
                log(f'  [{model}]   <dE>,     {lab:15s} {ad_E:+.5f}     {rp_E:+.5f}     {sc_E:+.5f}     {ad_E / sc_E - 1 if sc_E else float("nan"):+.1e}')
                r[k] = dict(ad_W=ad_W, rp_W=rp_W, rp_E=rp_E, sc_W=sc_W, ad_E=ad_E, sc_E=sc_E, exact=exact[k], scan=o)
            log(f'  [{model}] scans {time.time() - t2:.0f} s')
            res[model] = r
    np.savez(os.path.join(OUT, f'dipole_physics_{TAG}.npz'), res=np.array(res, dtype=object), W_an=W_an,
             n=n, sigx=SIGX, h=H)


if __name__ == '__main__':
    main()
