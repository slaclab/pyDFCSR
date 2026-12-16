"""
Single-dipole study (run_dipole_study.py, progress_facet_bc20.md 14): 2D vs 2D without the transverse force vs 1D,
against the dipole length in formation lengths and against Derbenev's parameter sigma_x / (sigma_z^(2/3) R^(1/3)).

    python dipole_study_plots.py

At the end of the 1 m drift after the dipole (and at the dipole exit for the energy): CSR mean energy change, its
2D/1D ratio; eps_nx with 0th / 1st / 3rd order dispersion removed and its CSR growth over CSR off; the fraction of
the growth the transverse force removes, (eps_noT - eps_2D) / (eps_noT - eps_off); the CSR centroid change
(dx, dx'). Writes benchmark_results/dipole_study/dipole_study.png and dipole_study.txt.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import compare_csr_runs as C
import run_dipole_study as DS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'dipole_study')
LSCAN = ('L0.5', 'L1', 'L2', 'L4', 'L8', 'L10')
SSCAN = ('sx50', 'L2', 'sx500', 'sx1000', 'sx2000')
MODELS = (('2d', '2D', '#4a3aa7'), ('2dnoT', '2D, no transverse force', '#2a78d6'), ('1d', '1D', '#eb6834'))


def load(name):
    f = os.path.join(RES, name + '.npz')
    return np.load(f) if os.path.exists(f) else None


def case_stats(c):
    o = load(f'dp_off_{c}')
    if o is None:
        return None
    p0 = float(o['p0c'])
    co = o['coords_end']
    names = list(o['names'])
    kB = names.index('B')
    out = {'off': {f'e{k}': C.emit_n(co, p0, k) * 1e6 for k in (0, 1, 3)}}
    out['off']['sz'] = co[4].std() * 1e6
    for m, *_ in MODELS:
        d = load(f'dp_{m}_{c}')
        if d is None:
            continue
        cc = d['coords_end']
        r = {f'e{k}': C.emit_n(cc, p0, k) * 1e6 for k in (0, 1, 3)}
        r['dE'] = (cc[5].mean() - co[5].mean()) * p0 / 1e3                       # keV, at the end
        r['dE_B'] = (d['exit_mean'][kB, 5] - o['exit_mean'][kB, 5]) * p0 / 1e3   # keV, at the dipole exit
        r['dx'] = (cc[0].mean() - co[0].mean()) * 1e6
        r['dxp'] = (cc[1].mean() - co[1].mean()) * 1e6
        out[m] = r
    return out


def main():
    S = {c: case_stats(c) for c in DS.CASES}
    LF = DS.LF
    xL = {c: DS.CASES[c]['L'] / LF for c in DS.CASES}
    xD = {c: DS.CASES[c]['sx'] / (DS.SZ ** (2 / 3) * DS.R0 ** (1 / 3)) for c in DS.CASES}
    lines = [f'single dipole, R = {DS.R0} m, sigma_z = {DS.SZ * 1e6:.0f} um, L_f = {LF:.3f} m; energies in keV, emittances in um, '
             'dx in um, dx\' in urad (CSR on - CSR off)']
    for c in DS.CASES:
        s = S[c]
        if s is None:
            continue
        lines.append(f'{c:7s} L/L_f {xL[c]:4.1f}  Derbenev {xD[c]:.3f}  off: eps {s["off"]["e0"]:.3f} / {s["off"]["e1"]:.3f} / '
                     f'{s["off"]["e3"]:.3f}, sigma_z {s["off"]["sz"]:.1f}')
        for m, lab, _ in MODELS:
            if m in s:
                r = s[m]
                lines.append(f'   {lab:24s} dE(B exit) {r["dE_B"]:+8.2f}  dE(end) {r["dE"]:+8.2f}  eps {r["e0"]:.3f} / {r["e1"]:.3f} / '
                             f'{r["e3"]:.3f}  dx {r["dx"]:+7.2f}  dx\' {r["dxp"]:+7.3f}')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(RES, 'dipole_study.txt'), 'w').write(txt + '\n')

    fig, axs = plt.subplots(2, 5, figsize=(21, 8.5))
    for row, (scan, xs, xlab, logx) in enumerate(((LSCAN, xL, 'dipole length L / L_f', False),
                                                  (SSCAN, xD, 'Derbenev σx / (σz^{2/3} R^{1/3})', True))):
        cs = [c for c in scan if S[c] is not None]
        x = [xs[c] for c in cs]
        a = axs[row, 0]
        for m, lab, col in MODELS:
            y = [S[c][m]['dE'] if m in S[c] else np.nan for c in cs]
            a.plot(x, y, 'o-' if m != '2d' else 's--', color=col, label=lab, ms=6 if m == '2d' else 4)
        a.set_title('CSR mean energy change at the end [keV]', loc='left', fontsize=9)
        a = axs[row, 1]
        for m, lab, col in MODELS[:2]:
            y = [S[c][m]['dE'] / S[c]['1d']['dE'] if (m in S[c] and '1d' in S[c]) else np.nan for c in cs]
            a.plot(x, y, 'o-', color=col, label=lab)
        a.axhline(1, color='#e1e0d9')
        a.set_title('energy change, ratio to 1D', loc='left', fontsize=9)
        for j, k in ((2, 'e1'), (3, 'e3')):
            a = axs[row, j]
            for m, lab, col in MODELS:
                y = [S[c][m][k] - S[c]['off'][k] if m in S[c] else np.nan for c in cs]
                a.plot(x, y, 'o-', color=col, label=lab)
            a.set_title(f'CSR emittance growth ε − ε_off, {"1st" if k == "e1" else "3rd"}-order dispersion removed [µm]',
                        loc='left', fontsize=9)
        a = axs[row, 4]
        for m, lab, col in MODELS:
            y = [S[c][m]['dxp'] if m in S[c] else np.nan for c in cs]
            a.plot(x, y, 'o-', color=col, label=lab)
        a.axhline(0, color='#e1e0d9')
        a.set_title("CSR centroid angle change Δx′ at the end [µrad]", loc='left', fontsize=9)
        for a in axs[row]:
            a.set_xlabel(xlab, fontsize=8)
            a.grid(color='#eeeeea')
            if logx:
                a.set_xscale('log')
            for sp in ('top', 'right'):
                a.spines[sp].set_visible(False)
        axs[row, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Single dipole (R = {DS.R0:g} m, σz = {DS.SZ * 1e6:.0f} µm, 5 GeV, 1 nC): top, length scan at σx = 200 µm; '
                 'bottom, beam-size scan at L = 2 L_f', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, 'dipole_study.png'), dpi=120)
    print('wrote dipole_study.png')


if __name__ == '__main__':
    main()
