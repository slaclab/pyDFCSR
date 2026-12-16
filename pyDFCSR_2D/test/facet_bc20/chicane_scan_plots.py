"""
Chirp scan of the 4-dipole chicane (run_chicane_scan.py): the BC20 scan's projected and slice properties
(scan_plots.props) and the CSR energy change per element, against the chirp factor f, for 2D, 2D without the
transverse force, 1D and CSR off; 2D at the final +-11 sigma x window (ch11_*).

    python chicane_scan_plots.py

Writes benchmark_results/chicane_scan/chicane_scan_props.png, chicane_scan_elements.png,
chicane_current_profiles.png and chicane_scan.txt.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import scan_plots as SP

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'chicane_scan')
F = (0.80, 0.90, 1.00, 1.05, 1.08, 1.10, 1.12, 1.15)
MODELS = [m for m in SP.MODELS if m[0] != 'tao']
ELE = ('B1', 'D1', 'B2', 'D2', 'B3', 'D3', 'B4', 'Df')
# the spot checks were run on the +-5 sigma recipe; the final 2D scan (ch11_*) has the +-11 sigma window
CHECKS = ()


def beams(name, f):
    a, b = os.path.join(RES, name + '.npz'), os.path.join(RES, f'ch_off_f{f:.3f}.npz')
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    d, o = np.load(a), np.load(b)
    return d, o


def element_dE(d, o):
    names = list(d['names'])
    cum = (d['exit_mean'][:, 5] - o['exit_mean'][:, 5]) * float(d['p0c']) / 1e3   # keV
    k = [names.index(e) for e in ELE]
    return np.diff(np.concatenate([[0.0], cum[k]]))


def main():
    R, E = {m: {} for m, *_ in MODELS}, {m: {} for m, *_ in MODELS}
    for m, *_ in MODELS:
        for f in F:
            b = beams(f'{"ch11" if m in ("2d", "2dnoT") else "ch"}_{m}_f{f:.3f}', f)
            if b is None:
                continue
            d, o = b
            R[m][f] = SP.props(d['coords_end'], o['coords_end'], float(d['p0c']))
            E[m][f] = element_dE(d, o)
    chk = {}
    for c in CHECKS:
        b = beams(f'ch_2d_f1.100_{c}', 1.10)
        if b is not None:
            chk[c] = (SP.props(b[0]['coords_end'], b[1]['coords_end'], float(b[0]['p0c'])), element_dE(*b))

    panels = [('ipk', 'peak current [kA]'), ('fwhm', 'current peak FWHM [µm]'), ('dE', 'CSR mean energy change [MeV]'),
              ('sE', 'rms energy spread [MeV]'),
              ('e0', 'εnx, nothing removed [µm]'), ('e1', 'εnx, 1st-order dispersion removed [µm]'),
              ('e2', 'εnx, 2nd-order removed [µm]'), ('e3', 'εnx, 3rd-order removed [µm]'),
              ('sEslice', 'mean slice energy spread [keV]\n(0.5 µm slices, 90% of the charge)'),
              ('sEpk', 'slice energy spread at the current peak [keV]'), ('dEpk', 'CSR energy change of the peak slice [MeV]'),
              ('epk', 'slice εnx at the current peak [µm]\n(slice dispersion removed)')]
    fig, axs = plt.subplots(3, 4, figsize=(18, 11.5))
    for a, (k, t) in zip(axs.flat, panels):
        for m, lab, col, ls in MODELS:
            if m == 'off' and k in ('dE', 'dEpk'):
                continue
            pts = sorted((f, v[k]) for f, v in R[m].items())
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, marker='o' if m != 'off' else 's', ls=ls, color=col, lw=1.6, ms=4, label=lab)
        for c, mk in zip(chk, ('^', 'v', '<', '>')):
            a.plot([1.10], [chk[c][0][k]], mk, color='#1baf7a', ms=6, mfc='none', label=f'2D check: {c}' if k == 'ipk' else None)
        a.set_title(t, loc='left', fontsize=10)
        a.set_xlabel('chirp factor f (shear −180 f GeV/c/m)', fontsize=8)
        a.grid(color='#eeeeea')
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle('4-dipole benchmark chicane (5 GeV, 1 nC) at the exit vs the initial chirp: projected and slice '
                 'properties, 1M particles', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RES, 'chicane_scan_props.png'), dpi=120)

    fig, axs = plt.subplots(2, 4, figsize=(17, 7.5))
    for j, (a, e) in enumerate(zip(axs.flat, ELE)):
        for m, lab, col, ls in MODELS:
            if m == 'off':
                continue
            pts = sorted((f, v[j]) for f, v in E[m].items())
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, 'o-', color=col, lw=1.6, ms=4, label=lab)
        a.set_title(f'{e}: ⟨ΔE⟩ [keV]', loc='left')
        a.axhline(0, color='#e1e0d9', lw=0.8)
        a.set_xlabel('chirp factor f', fontsize=8)
        a.grid(color='#eeeeea')
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('chicane: CSR mean energy change collected in each element vs chirp', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, 'chicane_scan_elements.png'), dpi=120)

    fig, axs = plt.subplots(1, len(F), figsize=(2.7 * len(F), 3.3), sharey=False)
    for a, f in zip(axs, F):
        for m, lab, col, ls in MODELS:
            if f in R[m]:
                zc, I = R[m][f]['_prof']
                a.plot(zc * 1e6, I / 1e3, color=col, ls=ls, lw=1.2, label=lab)
        a.set_xlim(-60, 60)
        a.set_title(f'f = {f:.2f}', loc='left')
        a.set_xlabel('z − z_peak [µm]')
        a.grid(color='#eeeeea')
    axs[0].set_ylabel('current [kA]')
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle('chicane: current profile at the exit (0.5 µm bins)', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(RES, 'chicane_current_profiles.png'), dpi=120)

    keys = [k for k, _ in panels]
    lines = ['units: ipk kA, fwhm um, dE MeV, sE MeV, e0-e3 um, sEslice keV, sEpk keV, dEpk MeV, epk um; per element keV',
             'f      model                      ' + ' '.join(f'{k:>8s}' for k in keys) + '   ' + ' '.join(f'{e:>7s}' for e in ELE)]
    for f in F:
        for m, lab, *_ in MODELS:
            if f in R[m]:
                lines.append(f'{f:.2f}   {lab:26s} ' + ' '.join(f'{R[m][f][k]:8.3f}' for k in keys) + '   ' +
                             ' '.join(f'{v:7.1f}' for v in E[m][f]))
        lines.append('')
    for c, (p, e) in chk.items():
        lines.append(f'1.10   2D check {c:17s} ' + ' '.join(f'{p[k]:8.3f}' for k in keys) + '   ' + ' '.join(f'{v:7.1f}' for v in e))
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(RES, 'chicane_scan.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
