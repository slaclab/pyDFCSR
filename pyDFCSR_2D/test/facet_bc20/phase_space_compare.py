"""
Phase-space structure of the CSR effect at ENDBC20, 1D vs 2D (progress_facet_bc20.md 13). All runs track the
same 1M particles, so each particle's CSR-induced change is run - CSR off: d_delta = d pz, d_px, d_x. Slices
in the CSR-off final z (equal charge, 60 slices; plus the spike region in fixed 0.25 um bins).

    python phase_space_compare.py <off> <run> [<run> ...] [--tag name]

Per slice:
  mean d_delta (the projected energy kick), and its x dependence: the slope d(d_delta)/dx and the quadratic and
  cubic coefficients of a cubic fit in x_n = (x - <x>) / sigma_x, and the rms of d_delta left after the slice
  mean and after the linear fit (the intra-slice transverse-energy correlation and its nonlinear part);
  centroid d_x, d_px (slice-dependent deflection) and the rms of d_px within the slice;
  slice emittance (x, px) and the slice x-delta correlation (slice dispersion) of the final beam.
Maps of <d_delta> and <d_px> in (z, x_n) at ENDBC20 for each run.
Writes benchmark_results/facet_bc20/phase_space_<tag>.png and .txt.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'facet_bc20')
DIRS = (os.path.join(RES, 'runs_gpu'), os.path.join(RES, 'runs'))
ME = 0.51099895e6
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    'div', ['#0d366b', '#2a78d6', '#9ec5f4', '#f0efec', '#f4a3a2', '#e34948', '#7a1f1e'])
COLS = ['#4a3aa7', '#2a78d6', '#eb6834', '#1baf7a', '#898781']


def load(name):
    for d in DIRS:
        f = os.path.join(d, name + '.npz')
        if os.path.exists(f):
            z = np.load(f)
            return z['coords_end'], float(z['p0c'])
    raise FileNotFoundError(name)


def slice_stats(c, co, edges):
    """Per z slice (CSR-off final z): CSR-induced changes and final-beam slice quantities."""
    zo = co[4]
    idx = np.digitize(zo, edges) - 1
    out = {k: [] for k in ('zc', 'n', 'dd', 'slope', 'a2', 'a3', 'res0', 'res1', 'dx', 'dpx', 'dpx_rms',
                           'emit', 'eta')}
    for i in range(len(edges) - 1):
        m = idx == i
        n = int(m.sum())
        if n < 200:
            continue
        x0 = co[0, m]
        sx = x0.std()
        xn = (x0 - x0.mean()) / sx
        dd = c[5, m] - co[5, m]
        A = np.stack([np.ones(n), xn, xn ** 2, xn ** 3], 1)
        cf = np.linalg.lstsq(A, dd, rcond=None)[0]
        lin = np.linalg.lstsq(A[:, :2], dd, rcond=None)[0]
        x, px, d = c[0, m], c[1, m], c[5, m]
        cov = np.cov(np.stack([x, px, d]))
        # slice dispersion eta = <x d>/<d d>; slice emittance with it removed
        eta = cov[0, 2] / cov[2, 2] if cov[2, 2] > 0 else 0.0
        etap = cov[1, 2] / cov[2, 2] if cov[2, 2] > 0 else 0.0
        xr, pr = x - eta * (d - d.mean()), px - etap * (d - d.mean())
        g = (1 + d.mean()) * P0C / ME
        out['zc'].append(zo[m].mean())
        out['n'].append(n)
        out['dd'].append(dd.mean())
        out['slope'].append(lin[1] / sx)                 # d(d_delta)/dx [1/m]
        out['a2'].append(cf[2])
        out['a3'].append(cf[3])
        out['res0'].append(dd.std())
        out['res1'].append(np.std(dd - A[:, :2] @ lin))
        out['dx'].append((c[0, m] - x0).mean())
        out['dpx'].append((c[1, m] - co[1, m]).mean())
        out['dpx_rms'].append((c[1, m] - co[1, m]).std())
        out['emit'].append(np.sqrt(max(np.linalg.det(np.cov(xr, pr)), 0.0)) * g)
        out['eta'].append(eta)
    return {k: np.array(v) for k, v in out.items()}


def maps(c, co, zr, nz=120, nx=60):
    zo, x0 = co[4], co[0]
    xn = (x0 - x0.mean()) / x0.std()
    H = np.histogram2d(zo, xn, bins=(nz, nx), range=(zr, (-4, 4)))
    S = {}
    for k, v in (('dd', c[5] - co[5]), ('dpx', c[1] - co[1])):
        s = np.histogram2d(zo, xn, bins=(nz, nx), range=(zr, (-4, 4)), weights=v)[0]
        S[k] = np.where(H[0] > 20, s / np.maximum(H[0], 1), np.nan)
    return H[1], H[2], S


def main():
    global P0C
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else '_'.join(args[1:])
    if '--tag' in sys.argv:
        args.remove(tag)
    off, runs = args[0], args[1:]
    co, P0C = load(off)
    C = {r: load(r)[0] for r in runs}
    zo = co[4]
    # 60 equal-charge slices over the central 99% of the charge
    q = np.quantile(zo, np.linspace(0.005, 0.995, 61))
    S = {r: slice_stats(C[r], co, q) for r in runs}
    # the spike: the densest 4 um, in 0.25 um bins
    h, e = np.histogram(zo, bins=2000)
    zpk = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
    qs = np.arange(zpk - 3e-6, zpk + 3e-6 + 1e-12, 0.25e-6)
    SP = {r: slice_stats(C[r], co, qs) for r in runs}

    lines = [f'phase space at ENDBC20, CSR-induced changes per particle (run - {off}); spike at z = {zpk * 1e6:.2f} um']
    for r in runs:
        s, sp = S[r], SP[r]
        w = s['n'] / s['n'].sum()
        lines.append(f'{r}: charge-weighted over the 60 slices: rms of the slice mean d_delta {np.sqrt(np.sum(w * s["dd"] ** 2)) * 1e3:.3f} e-3, '
                     f'mean intra-slice rms d_delta {np.sum(w * s["res0"]) * 1e3:.3f} e-3 (after the linear x fit '
                     f'{np.sum(w * s["res1"]) * 1e3:.3f} e-3), mean |slope| {np.sum(w * np.abs(s["slope"])):.2f} 1/m, '
                     f'mean |a2| {np.sum(w * np.abs(s["a2"])) * 1e3:.3f} e-3, rms slice d_px {np.sqrt(np.sum(w * s["dpx"] ** 2)) * 1e6:.2f} urad, '
                     f'mean intra-slice rms d_px {np.sum(w * s["dpx_rms"]) * 1e6:.2f} urad')
        lines.append(f'   spike (+-3 um, 0.25 um bins): intra-slice rms d_delta {np.mean(sp["res0"]) * 1e3:.3f} e-3 '
                     f'(after the linear fit {np.mean(sp["res1"]) * 1e3:.3f} e-3), mean |slope| {np.mean(np.abs(sp["slope"])):.2f} 1/m, '
                     f'slice d_px centroid range {np.ptp(sp["dpx"]) * 1e6:.2f} urad, intra-slice rms d_px {np.mean(sp["dpx_rms"]) * 1e6:.2f} urad, '
                     f'slice emittance {np.mean(sp["emit"]) * 1e6:.2f} um')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(RES, f'phase_space_{tag}.txt'), 'w').write(txt + '\n')

    # figure: slice quantities (whole bunch and spike), then maps
    nr = 2 + len(runs)
    fig = plt.figure(figsize=(18, 3.1 * nr + 0.6))
    gs = fig.add_gridspec(nr, 5)
    panels = [('dd', 'slice mean Δδ [1e-3]', 1e3), ('slope', 'intra-slice dΔδ/dx [1/m]', 1),
              ('res1', 'rms Δδ left after linear x fit [1e-3]', 1e3), ('dpx', 'slice centroid Δpx [µrad]', 1e6),
              ('emit', 'slice εnx (slice dispersion removed) [µm]', 1e6)]
    for row, (SS, lab) in enumerate(((S, 'whole bunch, 60 equal-charge slices'), (SP, 'spike, 0.25 µm slices'))):
        for j, (k, t, sc) in enumerate(panels):
            a = fig.add_subplot(gs[row, j])
            for i, r in enumerate(runs):
                a.plot((SS[r]['zc'] - zpk) * 1e6, SS[r][k] * sc, color=COLS[i % len(COLS)], lw=1.3, label=r)
            if k == 'emit':
                so = slice_stats(co, co, q if row == 0 else qs)
                a.plot((so['zc'] - zpk) * 1e6, so['emit'] * sc, color='k', lw=1, ls='--', label=f'{off} (CSR off)')
            a.set_title(f'{t}\n{lab}', loc='left', fontsize=8)
            a.axhline(0, color='#e1e0d9', lw=0.8)
            a.set_xlabel('z − z_spike [µm] (CSR-off final z)', fontsize=7)
            a.tick_params(labelsize=7)
            if row == 0 and j == 0:
                a.legend(fontsize=7, frameon=False)
    zr = (np.quantile(zo, 0.005), np.quantile(zo, 0.995))
    for i, r in enumerate(runs):
        ze, xe, M = maps(C[r], co, zr)
        for j, (k, t, sc) in enumerate((('dd', '⟨Δδ⟩ [1e-3]', 1e3), ('dpx', '⟨Δpx⟩ [µrad]', 1e6))):
            a = fig.add_subplot(gs[2 + i, 2 * j:2 * j + 2])
            v = np.nanmax(np.abs(M[k])) * sc
            im = a.pcolormesh((ze - zpk) * 1e6, xe, M[k].T * sc, cmap=CMAP, norm=TwoSlopeNorm(0, -v, v), shading='flat')
            fig.colorbar(im, ax=a, pad=0.01)
            a.set_title(f'{r}: {t} in (z, x/σx) at ENDBC20', loc='left', fontsize=8)
            a.set_ylabel('(x − ⟨x⟩)/σx', fontsize=7)
            a.tick_params(labelsize=7)
        a = fig.add_subplot(gs[2 + i, 4])
        m = np.abs(co[4] - zpk) < 1.5e-6
        sel = np.flatnonzero(m)[::max(1, m.sum() // 20000)]
        a.scatter((co[0, sel] - co[0, sel].mean()) * 1e6, (C[r][5, sel] - co[5, sel]) * 1e3, s=0.3, color=COLS[i % len(COLS)])
        a.set_title(f'{r}: Δδ vs x inside the spike (±1.5 µm)', loc='left', fontsize=8)
        a.set_xlabel('x − ⟨x⟩ [µm]', fontsize=7)
        a.set_ylabel('Δδ [1e-3]', fontsize=7)
        a.tick_params(labelsize=7)
    fig.suptitle(f'BC20, Sergei\'s beam: CSR-induced phase-space change at ENDBC20 per particle (run − {off})',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    f = os.path.join(RES, f'phase_space_{tag}.png')
    fig.savefig(f, dpi=110)
    print('wrote', f)


if __name__ == '__main__':
    main()
