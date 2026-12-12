"""
Where along the chicane does the replayed-layout slope exceed the free-structure slope
(progress_gpu.md 26)? For one recipe variant at chirp x F: per-kick energy increments of
  - free runs at theta (1 +- H), H = 0.5%;
  - replays of the theta_0 layout at theta (1 +- 1e-4), with the band edges re-solved (--reband) or not;
each kick's contribution to d<dE>/dtheta. Writes benchmark_results/gpu_diff/chicane_slope_by_kick_<variant>.json.

    python chicane_slope_by_kick.py <variant> [--reband] [--f 0.25]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chicane_structure_attrib as A  # noqa: E402
import chicane_recipe_scan as S  # noqa: E402


def run_traced(cfgf, c0, E0, theta, structure=None):
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    trace = []
    orig = CSR2DDiff._kick

    def kick(self, step_count):
        before = float(self.tp.pz.mean())
        orig(self, step_count)
        trace.append((float(self.beam.position), (float(self.tp.pz.mean()) - before) * E0 / 1e3))
    CSR2DDiff._kick = kick
    try:
        dE, d = S.run_free(CSR2DDiff, cfgf, c0, E0, theta, structure=structure)
    finally:
        CSR2DDiff._kick = orig
    return dE, d, trace


def main():
    import tempfile
    import yaml
    name = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        f = S.config(tmp, A.F)
        cfg = yaml.safe_load(open(f))
        for blk, kv in A.VARIANTS[name].items():
            for k, v in kv.items():
                if v is None:
                    cfg[blk].pop(k, None)
                else:
                    cfg[blk][k] = v
        yaml.safe_dump(cfg, open(f, 'w'))
        c0, E0 = S.initial_beam(f)
        th = S.THETA0
        _, d0, _ = run_traced(f, c0, E0, th)
        rec = d0.record
        del d0
        h, H = 1e-4, 0.005
        if '--reband' in sys.argv:
            os.environ['PYDFCSR_REBAND'] = '1'
        _, _, rp = run_traced(f, c0, E0, th * (1 + h), structure=rec)
        _, _, rm = run_traced(f, c0, E0, th * (1 - h), structure=rec)
        os.environ.pop('PYDFCSR_REBAND', None)
        _, _, fp = run_traced(f, c0, E0, th * (1 + H))
        _, _, fm = run_traced(f, c0, E0, th * (1 - H))
    rows = []
    for (s, a), (_, b), (_, c), (_, e) in zip(rp, rm, fp, fm):
        rows.append(dict(s=s, replay=(a - b) / (2 * h * th), free=(c - e) / (2 * H * th)))
    out = os.path.join(S.OUT, f'chicane_slope_by_kick_{name}{"_reband" if "--reband" in sys.argv else ""}.json')
    json.dump(rows, open(out, 'w'), indent=1)
    edges = [(0.0, 0.1, 'D0'), (0.1, 0.6002, 'B1'), (0.6002, 5.606, 'D1'), (5.606, 6.1062, 'B2'), (6.1062, 7.1062, 'D2'),
             (7.1062, 7.6064, 'B3'), (7.6064, 12.6122, 'D3'), (12.6122, 13.1124, 'B4'), (13.1124, 13.4, 'Df')]
    print(f'{name}{" reband" if "--reband" in sys.argv else ""}: contribution to d<dE>/dtheta by element [keV/rad]')
    for lo, hi, el in edges:
        sel = [r for r in rows if lo <= r['s'] < hi]
        print(f'  {el:3s} ({len(sel):3d} kicks): replay {sum(r["replay"] for r in sel):+.4e}  free {sum(r["free"] for r in sel):+.4e}')
    print(f'  total: replay {sum(r["replay"] for r in rows):+.4e}  free {sum(r["free"] for r in rows):+.4e}')


if __name__ == '__main__':
    main()
