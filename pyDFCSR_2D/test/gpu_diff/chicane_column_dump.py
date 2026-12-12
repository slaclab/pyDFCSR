"""
Per-column wake contributions of one kick (PYDFCSR_DUMP_AT) for replays of the theta_0 layout at theta_0 and
theta_0 (1 + h), band edges re-solved: which columns carry the replayed-layout slope (progress_gpu.md 26).

    python chicane_column_dump.py <variant> <s_kick> [--h 1e-4]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chicane_structure_attrib as A  # noqa: E402
import chicane_recipe_scan as S  # noqa: E402


def main():
    import tempfile
    import yaml
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    name, at = sys.argv[1], sys.argv[2]
    h = S.opt('--h', 1e-4, float)
    os.environ.update(PYDFCSR_SPLIT='1', PYDFCSR_DUMP_AT=at)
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
        os.environ['PYDFCSR_DUMP_FILE'] = os.path.join(tmp, 'free.npz')
        _, d0 = S.run_free(CSR2DDiff, f, c0, E0, th)
        rec = d0.record
        del d0
        os.environ['PYDFCSR_REBAND'] = '1'
        out = {}
        for tag, fac in (('a', 1.0), ('b', 1 + h)):
            os.environ['PYDFCSR_DUMP_FILE'] = os.path.join(tmp, tag + '.npz')
            S.run_free(CSR2DDiff, f, c0, E0, th * fac, structure=rec)
            out[tag] = dict(np.load(os.path.join(tmp, tag + '.npz')))
    a, b = out['a'], out['b']
    dst = os.path.join(S.OUT, f'chicane_column_dump_{name}_{at}.npz')
    np.savez(dst, **{f'a_{k}': v for k, v in a.items()}, **{f'b_{k}': v for k, v in b.items()}, h=h)
    d = (b['contrib'] - a['contrib']) / (h * th)
    print(f'kick t = {float(a["t"]):.4f}: {a["contrib"].size} columns; slope of the mesh sum {d.sum():+.4e} MeV/m/rad')
    for k in (0, 1, 2):
        m = a['reg'] == k
        dd = np.sort(np.abs(d[m]))[::-1]
        print(f'  region {k}: {m.sum():6d} columns, value {a["contrib"][m].sum():+9.3f}, slope {d[m].sum():+.4e}; '
              f'largest |column slope| ' + ', '.join(f'{v:.2e}' for v in dd[:5]) +
              f'; top 1% of columns carry {dd[:max(1, m.sum() // 100)].sum() / max(dd.sum(), 1e-300):.0%} of sum |.|')
    m = a['reg'] == 2
    i = np.argsort(-np.abs(d * m))[:12]
    print('  top extra-region columns: pt, sp, lo_a, w_a, lo_b, w_b, slot, contrib_a, column slope')
    for j in i:
        print(f'    {a["pt"][j]:4d} {a["sp"][j]:9.5f} {a["lo"][j]:+.4e} {a["w"][j]:.4e} {b["lo"][j]:+.4e} {b["w"][j]:.4e} '
              f'{a["slot"][j]} {a["contrib"][j]:+.3e} {d[j]:+.3e}')


if __name__ == '__main__':
    main()
