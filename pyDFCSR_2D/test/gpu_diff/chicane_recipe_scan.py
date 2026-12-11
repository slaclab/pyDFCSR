"""
The chicane theta scan with the current reference recipe (run 2dRp of chicane_2d_vs_1d.py: peak frame,
capped z smoothing, charge mesh 12 x 40, error-based x' refinement everywhere, near_adapt, 100 x' nodes,
20 m prehistory, drift-causal and straight-section reach), N particles, the initial z:pz shear scaled
by f. theta drives all four bends and their edges.

  free  <f> <d> ...    free-structure forward runs at theta (1 + d)
  grad  <f> <d> ...    autodiff d<dE>/dtheta at theta (1 + d) (checkpointed); at d = 0 also central
                       differences with the structure replayed (theta +- 1e-4)
  1d    <f> <d> ...    the 1D model at the same angles (free)
  plot  <f> ...        the figure from the saved results

    CC=$CONDA_PREFIX/bin/gcc python chicane_recipe_scan.py free 0.25 -0.02 -0.015 ... [--n 200000]
Results: benchmark_results/gpu_diff/chicane_recipe_scan.json (one entry per run) and .txt;
figure benchmark_results/gpu_diff/chicane_recipe_scan.png.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
OUT = os.path.join(HERE, '..', 'benchmark_results', 'gpu_diff')
RES = os.path.join(OUT, 'chicane_recipe_scan.json')
THETA0 = 0.0483
BENDS = {'B1': (+1, 'E2'), 'B2': (-1, 'E1'), 'B3': (-1, 'E2'), 'B4': (+1, 'E1')}
DEV = 'cuda'


def opt(name, default, cast=str):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


N = opt('--n', 200000, int)


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, 'chicane_recipe_scan.txt'), 'a') as fh:
        fh.write(msg + '\n')


def save(entry):
    data = json.load(open(RES)) if os.path.exists(RES) else []
    data.append(entry)
    json.dump(data, open(RES, 'w'), indent=1)


def config(tmp, f, one_d=False):
    import chicane_2d_vs_1d as C
    C.OUT = tmp
    os.makedirs(os.path.join(tmp, 'inputs'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'runs'), exist_ok=True)
    cfg = yaml.safe_load(open(C.config('2dRp')))
    beam = yaml.safe_load(open(cfg['input_beam']['distgen_input_file']))
    beam['n_particle'] = N
    beam['transforms']['s1']['shear_coefficient']['value'] = -180.0 * f
    bf = os.path.join(tmp, 'beam.yaml')
    yaml.safe_dump(beam, open(bf, 'w'))
    cfg['input_beam']['distgen_input_file'] = bf
    cfg['CSR_integration']['ibp_check'] = 0                   # a CPU-side diagnostic, not part of the result
    cfg['CSR_computation'].update(workdir=tmp, write_wakes=False, backend='torch', device=DEV, torch_compile=True,
                                  torch_bands=True, torch_deposit=True)
    if one_d:
        cfg['CSR_1D'] = dict(kick_interp='linear', bin_mode='peak', bins_per_fwhm=20)
    fn = os.path.join(tmp, 'cfg1d.yaml' if one_d else 'cfg.yaml')
    yaml.safe_dump(cfg, open(fn, 'w'))
    return fn


def make_params(theta, grad=False):
    import torch
    th = torch.tensor(theta, dtype=torch.float64, device=DEV, requires_grad=grad)
    params = {}
    for b, (sgn, edge) in BENDS.items():
        params[(b, 'angle')] = sgn * th
        params[(b, edge)] = sgn * th
    return th, params


def initial_beam(cfgf):
    import torch
    from pyDFCSR_2D import CSR2D
    with contextlib.redirect_stdout(io.StringIO()):
        ref = CSR2D(input_file=cfgf)
    p0 = ref.beam.particle
    return torch.as_tensor(np.stack([p0.x, p0.px, p0.y, p0.py, p0.z, p0.pz])).to(DEV), ref.beam.init_energy


def run_free(cls, cfgf, c0, E0, theta, structure=None):
    import torch
    _, params = make_params(theta)
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        d = cls(input_file=cfgf, coords=c0.clone(), params=params, device=DEV, structure=structure)
        d.run()
    return (float(d.tp.pz.mean()) - float(c0[5].mean())) * E0 / 1e3, d


def main():
    import torch
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    from pyDFCSR_2D.torch_backend.csr1d_diff import CSR1DDiff
    mode = sys.argv[1]
    f = float(sys.argv[2])
    skip = {str(N), str(opt('--k', 22, int))} if '--k' in sys.argv else {str(N)}
    ds = [float(a) for a in sys.argv[3:] if not a.startswith('--') and a not in skip]
    if mode == 'plot':
        return plot(f)
    with tempfile.TemporaryDirectory() as tmp:
        cfg2 = config(tmp, f)
        cfgf = config(tmp, f, one_d=True) if mode == '1d' else cfg2
        c0, E0 = initial_beam(cfg2)                 # the 2D driver reads the beam (CSR2D rejects the CSR_1D block)
        for dd in ds:
            th = THETA0 * (1 + dd)
            t0 = time.time()
            if mode in ('free', '1d'):
                cls = CSR2DDiff if mode == 'free' else CSR1DDiff
                dE, d = run_free(cls, cfgf, c0, E0, th)
                entry = dict(mode=mode, f=f, d=dd, dE=dE, kicks=len(d.structure), time=time.time() - t0, n=N)
                log(f'  [{mode} f={f:g}] theta (1 {dd:+.3%}): <dE> = {dE:.4f} keV, {len(d.structure)} kicks, {time.time() - t0:.0f} s')
            else:
                thv, params = make_params(th, grad=True)
                pz0 = float(c0[5].mean())
                # segment checkpointing (progress_gpu.md 10): the beam every K steps, not at all 489
                with contextlib.redirect_stdout(io.StringIO()):
                    d = CSR2DDiff(input_file=cfgf, coords=c0.clone(), params=params, device=DEV, checkpoint=True,
                                  segment=opt('--k', 22, int))
                    d.run()
                dEt = d.segment_gradient(lambda tp: (tp.pz.mean() - pz0) * E0 / 1e3)
                g = float(thv.grad)
                entry = dict(mode=mode, f=f, d=dd, dE=float(dEt), grad=g, kicks=len(d.structure), time=time.time() - t0, n=N,
                             mem=torch.cuda.max_memory_allocated() / 2 ** 30)
                msg = (f'  [grad f={f:g}] theta (1 {dd:+.3%}): <dE> = {float(dEt):.4f} keV, autodiff {g:+.5e} keV/rad, '
                       f'peak {entry["mem"]:.1f} GB')
                if dd == 0.0:
                    rec = d.record
                    del d
                    h = 1e-4
                    ep = run_free(CSR2DDiff, cfgf, c0, E0, th * (1 + h), structure=rec)[0]
                    em = run_free(CSR2DDiff, cfgf, c0, E0, th * (1 - h), structure=rec)[0]
                    entry['replay_fd'] = (ep - em) / (2 * h * th)
                    msg += f', replayed FD {entry["replay_fd"]:+.5e}'
                log(msg + f' ({time.time() - t0:.0f} s)')
            save(entry)


def plot(f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = [e for e in json.load(open(RES)) if abs(e['f'] - f) < 1e-12]
    fig, a = plt.subplots(figsize=(9, 5.4))
    for mode, col, lab in (('free', '#2a78d6', '2D, current recipe (each run its own structure)'), ('1d', '#1baf7a', '1D model')):
        pts = sorted((e['d'], e['dE']) for e in data if e['mode'] == mode)
        if pts:
            x, y = zip(*pts)
            a.plot([100 * v for v in x], y, 'o-' if mode == 'free' else 's--', color=col, lw=2, ms=7, label=lab)
    first = True
    for e in sorted((e for e in data if e['mode'] == 'grad'), key=lambda e: e['d']):
        xs = np.array([-0.6, 0.6])
        a.plot(100 * e['d'] + xs, e['dE'] + e['grad'] * THETA0 * xs / 100, color='#A4001D', lw=2.5,
               label='2D autodiff tangents' if first else None)
        first = False
    a.set_xlabel('change of the bend angle θ [%]')
    a.set_ylabel('⟨ΔE⟩ [keV]')
    a.grid(color='#e6e6e6')
    a.legend(frameon=False, fontsize=11)
    a.set_title(f'Benchmark chicane, chirp × {f:g}: autodiff vs the free-structure curve', loc='left', fontsize=13,
                weight='bold')
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'chicane_recipe_scan_f{f:g}.png'), dpi=200)
    print('written', os.path.join(OUT, f'chicane_recipe_scan_f{f:g}.png'))


if __name__ == '__main__':
    main()
