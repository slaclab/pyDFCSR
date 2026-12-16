"""
Projected longitudinal wakes along the 4-dipole chicane, nominal chirp (run_chicane_scan.py): 2D (ch11_2d_f1.000, the
+-11 sigma recipe) vs 1D (ch_1d_f1.000, the 2D z smoothing), and the 2D wake maps, at kicks through B1 ... B4.

    python chicane_wakes_plot.py [run2d [run1d]]
Writes benchmark_results/chicane_scan/chicane_wake_zproj_2d_vs_1d.png and chicane_wake_maps_long.png.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import plot_bc20_wakes as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'chicane_scan')
P.EXTRA_DIRS.append(RES)
R2, R1 = (sys.argv[1:] + ['ch11_2d_f1.000', 'ch_1d_f1.000'][len(sys.argv[1:]):])[:2]
PICK = [(0.35, 'B1 mid'), (0.60, 'B1 exit'), (3.0, 'D1'), (5.86, 'B2 mid'), (6.10, 'B2 exit'), (6.6, 'D2'),
        (7.36, 'B3 mid'), (7.60, 'B3 exit'), (8.0, 'D3 start'), (10.0, 'D3 mid'), (12.5, 'D3 end'), (12.86, 'B4 mid'),
        (13.11, 'B4 exit'), (13.30, 'Df')]


def main():
    A, D = P.load2d(R2), P.load1d(R1)
    nc = 7
    nr = int(np.ceil(len(PICK) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.0 * nr + 1.0), squeeze=False)
    for ax, (s, lab) in zip(axs.flat, PICK):
        r = A[P.nearest(A, s)]
        zm = P.zmid(r)
        ax.axhline(0, color=P.GRID, lw=0.8)
        s1 = min(D, key=lambda k: abs(k - r['s']))
        off = ''
        if abs(s1 - r['s']) < 0.12:
            z1, w1 = D[s1]
            ax.plot((z1 - zm) * 1e6, w1, color=P.COL['1d'], lw=1.3, ls=(0, (3, 1.5)))
            if abs(s1 - r['s']) > 2e-3:
                off = f' (1D {s1:.2f})'
        ax.plot((r['z'] - zm) * 1e6, P.proj(r, r['W']), color=P.COL['q'], lw=1.5)
        ax.set_title(f"{lab}, s = {r['s']:.2f} m{off}", loc='left', pad=1.5, fontsize=8)
        ax.set_xlim((r['z'][0] - zm) * 1e6, (r['z'][-1] - zm) * 1e6)
        ax.tick_params(labelsize=6.5, length=1.5)
    for ax in axs[:, 0]:
        ax.set_ylabel('W [MeV/m]')
    for ax in axs[-1]:
        ax.set_xlabel('z − z_mid [µm]  (head at +z)')
    fig.suptitle('4-dipole chicane, nominal chirp (f = 1.00): longitudinal CSR wake projected on z, 2D vs 1D',
                 x=0.01, y=0.995, ha='left', fontsize=11)
    h = [plt.Line2D([], [], color=P.COL['q'], lw=1.5), plt.Line2D([], [], color=P.COL['1d'], lw=1.3, ls=(0, (3, 1.5)))]
    fig.legend(h, ['2D (±11σ recipe, charge-weighted over ξ)', '1D (same z smoothing as 2D)'], loc='upper left',
               bbox_to_anchor=(0.01, 0.955), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.6, w_pad=0.4)
    fig.savefig(os.path.join(RES, 'chicane_wake_zproj_2d_vs_1d.png'), dpi=130)

    fig, axs = plt.subplots(nr, nc, figsize=(2.4 * nc, 2.1 * nr + 0.9), squeeze=False)
    for ax, (s, lab) in zip(axs.flat, PICK):
        r = A[P.nearest(A, s)]
        zm = P.zmid(r)
        M = r['W']
        v = np.abs(M).max()
        ax.pcolormesh((r['z'] - zm) * 1e6, r['xi'] * 1e6, M, cmap=P.CMAP, norm=TwoSlopeNorm(0, -v, v), shading='nearest')
        ax.set_title(f"{lab}, s = {r['s']:.2f} m", loc='left', pad=1.5, fontsize=8)
        ax.text(0.03, 0.04, f'{M.min():.3g} … {M.max():.3g}', transform=ax.transAxes, fontsize=6.5,
                bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))
        ax.tick_params(labelsize=6.5, length=1.5)
    for ax in axs[:, 0]:
        ax.set_ylabel('ξ [µm]')
    for ax in axs[-1]:
        ax.set_xlabel('z − z_mid [µm]')
    fig.suptitle('4-dipole chicane, nominal chirp: 2D longitudinal wake W(z, ξ) [MeV/m], each panel normalised to its own '
                 'max |W| (red > 0, blue < 0)', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.6, w_pad=0.4)
    fig.savefig(os.path.join(RES, 'chicane_wake_maps_long.png'), dpi=130)
    print('wrote chicane_wake_zproj_2d_vs_1d.png, chicane_wake_maps_long.png')


if __name__ == '__main__':
    main()
