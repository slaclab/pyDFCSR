"""
Which structural decision makes the coarse 2D chicane result jump with theta (progress_gpu.md 19)?
Free-structure forward runs of the coarse 20k chicane at chirp scale F (0.25) and theta (1 + d) for
the given d; per kick the energy increment (mean pz change at the kick) and the structure: kick
position, history snapshot set, mesh, layout column count, x' refinement selection per round.
Then, for neighbouring runs, the kicks whose increments differ most and what differs there.

    python chicane_structure_diff.py [d ...] [--compile]
Saves /tmp/chicane_structure_<d>.pkl and appends to benchmark_results/gpu_diff/chicane_structure_diff.txt.
"""
import contextlib
import io
import os
import pickle
import sys
import tempfile

import numpy as np
import yaml
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chicane_gradients as CG  # noqa: E402
from pyDFCSR_2D import CSR2D  # noqa: E402
from pyDFCSR_2D.torch_backend.diff import CSR2DDiff  # noqa: E402

F = 0.25
DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cuda'


def log(msg):
    print(msg, flush=True)
    open(os.path.join(CG.OUT, 'chicane_structure_diff.txt'), 'a').write(msg + '\n')


def run(cfgf, c0, d):
    th = torch.tensor(CG.THETA0 * (1 + d), dtype=torch.float64, device=DEV)
    params = {}
    for b, (sgn, edge) in CG.BENDS.items():
        params[(b, 'angle')] = sgn * th
        params[(b, edge)] = sgn * th
    trace = []
    orig = CSR2DDiff._kick

    def kick(self, step_count):
        before = float(self.tp.pz.mean())
        orig(self, step_count)
        trace.append((float(self.beam.position), float(self.tp.pz.mean()) - before))
    CSR2DDiff._kick = kick
    try:
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            dd = CSR2DDiff(input_file=cfgf, coords=c0.clone(), params=params, device=DEV)
            dd.run()
    finally:
        CSR2DDiff._kick = orig
    return dd, trace


def summary(rec):
    cat, n_grp, patch, vxs, nx = rec['layout']
    return dict(t=rec['t'], n_times=len(rec['times']), times=tuple(rec['times']), cols=int(np.asarray(cat['lo']).size),
                n_grp=int(n_grp), n_patch=len(patch) if patch else 0,
                refine=[int(np.size(a)) for a in (rec['refine'] or [])],
                refine_sets=[np.asarray(a) for a in (rec['refine'] or [])],
                mesh_z=np.asarray(rec['mesh'][1]), mesh_x=np.asarray(rec['mesh'][0]),
                lo=np.asarray(cat['lo']), w=np.asarray(cat['w']))


def main():
    skip = {DEV}
    ds = [float(a) for a in sys.argv[1:] if not a.startswith('--') and a not in skip] or [0.0, 0.005, 0.01]
    res = {}
    if '--compare' in sys.argv:              # the runs were made separately (one process per angle)
        for d in ds:
            res[d] = pickle.load(open(f'/tmp/chicane_structure_{d:g}.pkl', 'rb'))
        return compare(ds, res)
    with tempfile.TemporaryDirectory() as tmp:
        cfgf = CG.config(tmp, 20000)
        cfg = yaml.safe_load(open(cfgf))
        bf = cfg['input_beam']['distgen_input_file']
        beam = yaml.safe_load(open(bf))
        beam['transforms']['s1']['shear_coefficient']['value'] = -180.0 * F
        yaml.safe_dump(beam, open(bf, 'w'))
        with contextlib.redirect_stdout(io.StringIO()):
            ref = CSR2D(input_file=cfgf)
        p0 = ref.beam.particle
        c0 = torch.as_tensor(np.stack([p0.x, p0.px, p0.y, p0.py, p0.z, p0.pz])).to(DEV)
        E0 = ref.beam.init_energy
        for d in ds:
            dd, trace = run(cfgf, c0, d)
            res[d] = dict(trace=trace, recs=[summary(r) for r in dd.structure], E0=E0,
                          dE=(float(dd.tp.pz.mean()) - float(c0[5].mean())) * E0 / 1e3)
            pickle.dump(res[d], open(f'/tmp/chicane_structure_{d:g}.pkl', 'wb'))
            log(f'  theta (1 + {d:g}): <dE> = {res[d]["dE"]:.4f} keV, {len(trace)} kicks')
    if len(ds) > 1:
        compare(ds, res)


def compare(ds, res):
    E0 = res[ds[0]]['E0']
    log(f'\n=== structure diff, f = {F:g}, theta steps {ds}')
    for d0, d1 in zip(ds[:-1], ds[1:]):
        a, b = res[d0], res[d1]
        inc_a = np.array([x[1] for x in a['trace']]) * E0 / 1e3
        inc_b = np.array([x[1] for x in b['trace']]) * E0 / 1e3
        diff = inc_b - inc_a
        log(f'  {d0:g} -> {d1:g}: total change {diff.sum():+.3f} keV over {diff.size} kicks; '
            f'median |per-kick change| {np.median(np.abs(diff)):.4f} keV')
        for k in np.argsort(-np.abs(diff))[:6]:
            ra, rb = a['recs'][k], b['recs'][k]
            same_times = ra['times'] == rb['times']
            ref_a = ra['refine']
            ref_b = rb['refine']
            same_ref = len(ref_a) == len(ref_b) and all(np.array_equal(x, y) for x, y in zip(ra['refine_sets'], rb['refine_sets']))
            log(f'    kick {k:3d} s = {ra["t"]:.4f} (vs {rb["t"]:.4f}): increment {inc_a[k]:+.3f} -> {inc_b[k]:+.3f} keV '
                f'(change {diff[k]:+.3f}); snapshots {ra["n_times"]}/{rb["n_times"]}{"" if same_times else " DIFFERENT SET"}; '
                f'columns {ra["cols"]}/{rb["cols"]}; patch {ra["n_patch"]}/{rb["n_patch"]}; '
                f'refined per round {ref_a}/{ref_b}{"" if same_ref else " (selection differs)"}')


if __name__ == '__main__':
    main()
