"""
Projected longitudinal wakes along BC20 on Sergei's beam: the converged 2D recipe against the converged 1D.

    python plot_2d_vs_1d.py [run2d [run1d]]        (default C2_xp, d1_g)

2D: the wake map projected on z with the charge weights over xi (plot_bc20_wakes.proj); 1D: the line-charge
wake at the nearest kick (within 12 cm; the csr1d kick placement runs its pre-pass with each run's own CSR_1D
settings, so the 1D and 2D schedules differ in places). Writes
benchmark_results/facet_bc20/bc20_wake_zproj_2d_vs_1d_<run2d>_<run1d>.png.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import plot_bc20_wakes as P

R2, R1 = (sys.argv[1:] + ['C2_xp', 'd1_g'][len(sys.argv[1:]):])[:2]
LAB = {'C3_m40': '2D, converged recipe on a 40×160 mesh', 'C2_xp': '2D, converged recipe (quantile frame, 1200 z, 24×80 mesh, x 0.1σ, ±11σ)',
       'd1_g': '1D, same z smoothing as 2D'}


def main():
    A, D = P.load2d(R2), P.load1d(R1)
    nc = 7
    nr = int(np.ceil(len(P.PICK) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.3 * nc, 1.8 * nr + 1.1), squeeze=False)
    for ax, (s, lab) in zip(axs.flat, P.PICK):
        r = A[P.nearest(A, s)]
        zm = P.zmid(r)
        ax.axhline(0, color=P.GRID, lw=0.8)
        s1 = min(D, key=lambda k: abs(k - r['s']))
        off = ''
        if abs(s1 - r['s']) < 0.12:
            z1, w1 = D[s1]
            ax.plot((z1 - zm) * 1e6, w1, color=P.COL['1d'], lw=1.3, ls=(0, (3, 1.5)))
            if abs(s1 - r['s']) > 2e-3:
                off = f' (1D at {s1:.2f})'
        ax.plot((r['z'] - zm) * 1e6, P.proj(r, r['W']), color=P.COL['q'], lw=1.5)
        ax.set_title(f"{lab}, s = {r['s']:.2f} m{off}", loc='left', pad=1.5)
        ax.set_xlim((r['z'][0] - zm) * 1e6, (r['z'][-1] - zm) * 1e6)
        ax.tick_params(labelsize=6, length=1.5)
    for ax in axs.flat[len(P.PICK):]:
        ax.axis('off')
    for ax in axs[:, 0]:
        ax.set_ylabel('W [MeV/m]')
    for ax in axs[-1]:
        ax.set_xlabel('z − z_mid [µm]  (head at +z)')
    fig.suptitle("BC20, Sergei's beam: longitudinal CSR wake projected on z, 2D vs 1D", x=0.01, y=0.995,
                 ha='left', fontsize=11, color=P.INK)
    h = [plt.Line2D([], [], color=P.COL['q'], lw=1.5), plt.Line2D([], [], color=P.COL['1d'], lw=1.3, ls=(0, (3, 1.5)))]
    fig.legend(h, [LAB.get(R2, R2) + ' (charge-weighted over ξ)', LAB.get(R1, R1)], loc='upper left',
               bbox_to_anchor=(0.01, 0.965), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)
    f = os.path.join(P.RES, f'bc20_wake_zproj_2d_vs_1d_{R2}_{R1}.png')
    fig.savefig(f, dpi=130)
    print('wrote', f)


if __name__ == '__main__':
    main()
