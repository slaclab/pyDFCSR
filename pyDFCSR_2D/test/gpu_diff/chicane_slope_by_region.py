"""
Which s' region of the wake carries the replayed-layout excess slope in the drifts after B2 and B3
(progress_gpu.md 26)? Per kick, the mesh sum of dE split into far (region 0), near (1), the extra regions
(previous bend, straight, drift-causal: >= 2) and the polar patch, for replays of the theta_0 layout at
theta (1 +- 1e-4) (band edges re-solved with --reband) and free runs at theta (1 +- 0.5%); the theta
derivative of each, summed over the kicks of each element.

    python chicane_slope_by_region.py <variant> [--reband] [--f 0.25]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chicane_structure_attrib as A  # noqa: E402
import chicane_recipe_scan as S  # noqa: E402
from chicane_slope_by_kick import run_traced  # noqa: E402

EDGES = [(0.0, 0.1, 'D0'), (0.1, 0.6002, 'B1'), (0.6002, 5.606, 'D1'), (5.606, 6.1062, 'B2'), (6.1062, 7.1062, 'D2'),
         (7.1062, 7.6064, 'B3'), (7.6064, 12.6122, 'D3'), (12.6122, 13.1124, 'B4'), (13.1124, 13.4, 'Df')]
CLS = ('far', 'near', 'extra', 'patch')


def split_run(*a, **kw):
    from pyDFCSR_2D.torch_backend import evaluate as EV
    EV.SPLIT_LOG.clear()
    run_traced(*a, **kw)
    return list(EV.SPLIT_LOG)


def main():
    import tempfile
    import yaml
    name = sys.argv[1]
    reb = '--reband' in sys.argv
    os.environ['PYDFCSR_SPLIT'] = '1'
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
        if reb:
            os.environ['PYDFCSR_REBAND'] = '1'
        rp = split_run(f, c0, E0, th * (1 + h), structure=rec)
        rm = split_run(f, c0, E0, th * (1 - h), structure=rec)
        os.environ.pop('PYDFCSR_REBAND', None)
        fp = split_run(f, c0, E0, th * (1 + H))
        fm = split_run(f, c0, E0, th * (1 - H))
    n = min(len(rp), len(rm), len(fp), len(fm))
    rows = [dict(s=rp[i][0], replay=[(a - b) / (2 * h * th) for a, b in zip(rp[i][1], rm[i][1])],
                 free=[(a - b) / (2 * H * th) for a, b in zip(fp[i][1], fm[i][1])],
                 val=rp[i][1]) for i in range(n)]
    tag = f'{name}{"_reband" if reb else ""}'
    json.dump(rows, open(os.path.join(S.OUT, f'chicane_slope_by_region_{tag}.json'), 'w'), indent=1)
    print(f'{tag}: d/dtheta of the mesh sum of dE per region [MeV/m/rad], summed over the kicks of each element '
          f'({len(rp)} {len(rm)} {len(fp)} {len(fm)} compute calls)')
    print('            ' + ''.join(f'{c:>24s}' for c in CLS))
    for lo, hi, el in EDGES:
        sel = [r for r in rows if lo <= r['s'] < hi]
        print(f'  {el:3s} {len(sel):3d}  ' + ''.join(
            f'  {sum(r["replay"][k] for r in sel):+10.3e}/{sum(r["free"][k] for r in sel):+10.3e}' for k in range(4)))
    print('  (each cell: replay / free)')


if __name__ == '__main__':
    main()
