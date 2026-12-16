"""Segment energies / emittances of BC20 runs on Sergei's beam vs CSR off (nocsr_1M): runs/ and runs_gpu/."""
import os
import sys

import numpy as np

import compare_1M as M

GPU = os.path.join(M.RUNS, '..', 'runs_gpu')


def half_off(off, h):
    """CSR off for a 500k half of the 1M beam (run_sergei_gpu half1M): the same particles of nocsr_1M. Without
    CSR the mean pz is the same at every element exit (checked: spread 0), so exit_mean is the half's own."""
    n = off['coords_end'].shape[1]
    idx = np.sort(np.random.default_rng(0).permutation(n)[:n // 2])
    if h == 'B':
        idx = np.setdiff1d(np.arange(n), idx)
    c = off['coords_end'][:, idx]
    em = np.array(off['exit_mean'])
    em[:, 5] = c[5].mean()
    return dict(coords_end=c, exit_mean=em)


# initial mean pz of the upsampled 2M / 4M beams (no CSR-off run for them: without CSR the mean pz stays at its
# initial value at every element exit, so this is their CSR-off exit_mean; rms dE is not available)
PZ0 = {'2M': -1.138418092165e-02, '4M': -1.138403618509e-02}


def big_off(off, tag, coords):
    em = np.array(off['exit_mean'])
    em[:, 5] = PZ0[tag]
    c = np.array(coords)
    c[5] = np.nan
    return dict(coords_end=c, exit_mean=em)


def main(names):
    off1 = np.load(os.path.join(M.RUNS, 'nocsr_1M.npz'))
    p0c = float(off1['p0c'])
    print(f'{"run":28s} {"->Q2ER":>7s} {"B2RE":>7s} {"drift+wig":>9s} {"B1RE":>7s} {"total":>7s} {"rms dE":>7s} '
          f'{"eps_nx 1/3":>12s} {"spike sl":>10s} kicks  time')
    for n in names:
        path = GPU if os.path.exists(os.path.join(GPU, n + '.npz')) else M.RUNS
        off = half_off(off1, n[-1]) if n[-6:-1] == '_half' else off1
        for tag in PZ0:
            if n.endswith('_' + tag):
                off = big_off(off1, tag, np.load(os.path.join(path, n + '.npz'))['coords_end'])
        old, M.RUNS = M.RUNS, path
        r = M.row(n, off, p0c)
        M.RUNS = old
        d = np.load(os.path.join(path, n + '.npz'))
        print(f'{n:28s} {r["sec"][0]:+7.3f} {r["sec"][1]:+7.3f} {r["sec"][2]:+9.3f} {r["sec"][3]:+7.3f} {r["total"]:+7.3f} '
              f'{r["rms"]:7.2f} {r["e1"]:6.2f}/{r["e3"]:5.2f} {r["sraw"]:5.1f}/{r["scor"]:4.1f} {int(d["n_kicks"]):4d} '
              f'{float(d["runtime"]) / 60:5.1f}m')


if __name__ == '__main__':
    main(sys.argv[1:])
