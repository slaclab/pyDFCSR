"""
Predicted FACET-II measurements downstream of BC20 vs the chirp factor f (progress_facet_bc20.md 13), from
tao_transport.py (the ENDBC20 beams of the scan tracked to the end of Sergei's lattice, no collective effects).

    python scan_transport_plots.py

  emittance at the IP diagnostics (IPWS1, IPOTR2, DSOTR): projected eps_nx with nothing removed (full beam), and
    with 1st / 3rd order dispersion removed (100k subsample);
  BPMs M4FF, M5FF, M1EX, M3EX: CSR-induced centroid shift dx = <x>(CSR) - <x>(CSR off); the energy loss one would
    infer as dx / eta_x * E; and the ENDBC20 centroid (dx0, dx0') fitted by least squares from the four BPMs with
    x = R11 dx0 + R12 dx0' (R from ENDBC20, tao_diag.py), against the true one;
  dump screen PDUMP: vertical profile (the spectrometer bends in y, eta_y = 0.070 m) and its rms.
Writes benchmark_results/facet_bc20/scan_transport.png, scan_transport_spectra.png and scan_transport.txt.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import compare_csr_runs as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'facet_bc20')
GPU = os.path.join(RES, 'runs_gpu')
F = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)
MODELS = (('2d', '2D', '#4a3aa7', '-'), ('2dnoT', '2D, no transverse force', '#2a78d6', '-'),
          ('1d', '1D', '#eb6834', '-'), ('off', 'CSR off', '#0b0b0b', '--'))
# optics from ENDBC20 (tao_diag.py): eta_x, R11, R12
BPM = {'M4FF': (0.0298, 0.748, 4.038), 'M5FF': (0.0178, 0.328, 3.744), 'M1EX': (-0.0936, -3.046, -5.034),
       'M3EX': (-0.1373, -4.254, -9.768)}
IP = ('IPWS1', 'IPOTR2', 'DSOTR')


def load(model, f):
    fn = os.path.join(GPU, f'transport_scan_{model}_f{f:.3f}.npz')
    return np.load(fn) if os.path.exists(fn) else None


def main():
    T = {m: {f: load(m, f) for f in F} for m, *_ in MODELS}
    p0 = float(T['off'][1.00]['p0c'])
    out = {m: {} for m, *_ in MODELS}
    A = np.array([[r11, r12] for _, r11, r12 in BPM.values()])
    for m, *_ in MODELS:
        for f in F:
            t, o = T[m][f], T['off'][f]
            if t is None or o is None:
                continue
            r = {}
            for d in IP:
                r[f'{d}_e0'] = float(t[f'{d}_emit_x']) * 1e6
                c = t[f'{d}_sub']
                for k in (1, 3):
                    r[f'{d}_e{k}'] = C.emit_n(c, p0, k) * 1e6
            dx = np.array([t[f'{b}_mean'][0] - o[f'{b}_mean'][0] for b in BPM])
            for (b, (eta, *_)), v in zip(BPM.items(), dx):
                r[f'{b}_dx'] = v * 1e6
                r[f'{b}_Einf'] = v / eta * p0 / 1e6
            fit = np.linalg.lstsq(A, dx, rcond=None)[0]
            r['fit_dx0'], r['fit_dxp0'] = fit[0] * 1e6, fit[1] * 1e6
            e0 = t['ENDBC20_mean'] - o['ENDBC20_mean']
            r['true_dx0'], r['true_dxp0'], r['true_dE'] = e0[0] * 1e6, e0[1] * 1e6, e0[5] * p0 / 1e6
            r['PDUMP_sy'] = float(t['PDUMP_std'][2]) * 1e3
            r['_pd'] = t['PDUMP_sub'][2]
            out[m][f] = r

    fig, axs = plt.subplots(3, 4, figsize=(18, 11.5))
    pan = [(axs[0, 0], 'IPWS1_e0', 'εnx at IPWS1, projected (nothing removed) [µm]'),
           (axs[0, 1], 'IPOTR2_e0', 'εnx at IPOTR2, projected [µm]'),
           (axs[0, 2], 'IPWS1_e1', 'εnx at IPWS1, 1st-order dispersion removed [µm]'),
           (axs[0, 3], 'IPWS1_e3', 'εnx at IPWS1, 3rd-order removed [µm]')]
    pan += [(axs[1, j], f'{b}_dx', f'{b}: CSR centroid shift Δx [µm]') for j, b in enumerate(BPM)]
    pan += [(axs[2, 0], 'M1EX_Einf', 'energy loss inferred at M1EX as Δx/η·E [MeV]'),
            (axs[2, 1], 'fit_dx0', 'ENDBC20 Δx₀ fitted from the 4 BPMs [µm]'),
            (axs[2, 2], 'fit_dxp0', "ENDBC20 Δx′₀ fitted from the 4 BPMs [µrad]"),
            (axs[2, 3], 'PDUMP_sy', 'rms y on the dump screen PDUMP [mm]')]
    for a, k, t in pan:
        for m, lab, col, ls in MODELS:
            if m == 'off' and k not in ('IPWS1_e0', 'IPOTR2_e0', 'IPWS1_e1', 'IPWS1_e3', 'PDUMP_sy'):
                continue
            pts = sorted((f, v[k]) for f, v in out[m].items())
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, marker='o' if m != 'off' else 's', ls=ls, color=col, lw=1.6, ms=4, label=lab)
            if k == 'M1EX_Einf' and m != 'off':
                pts = sorted((f, v['true_dE']) for f, v in out[m].items())
                x, y = zip(*pts)
                a.plot(x, y, ls=':', color=col, lw=1.2)
            if k in ('fit_dx0', 'fit_dxp0') and m != 'off':
                tk = 'true_dx0' if k == 'fit_dx0' else 'true_dxp0'
                pts = sorted((f, v[tk]) for f, v in out[m].items())
                x, y = zip(*pts)
                a.plot(x, y, ls=':', color=col, lw=1.2)
        a.set_title(t, loc='left', fontsize=9.5)
        a.set_xlabel('chirp factor f = h / h₀', fontsize=8)
        a.axhline(0, color='#e1e0d9', lw=0.8)
        a.grid(color='#eeeeea')
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    axs[2, 0].text(0.02, 0.04, 'dotted: true ⟨ΔE⟩', transform=axs[2, 0].transAxes, fontsize=8, color='#52514e')
    axs[2, 1].text(0.02, 0.04, 'dotted: true ENDBC20 value', transform=axs[2, 1].transAxes, fontsize=8, color='#52514e')
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("BC20 on Sergei's beam: predicted measurements downstream (Tao transport, no collective effects "
                 "after ENDBC20) vs the initial chirp", x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RES, 'scan_transport.png'), dpi=120)

    fig, axs = plt.subplots(1, len(F), figsize=(3.0 * len(F), 3.3), sharey=True)
    for a, f in zip(axs, F):
        for m, lab, col, ls in MODELS:
            if f in out[m]:
                y = out[m][f]['_pd'] * 1e3
                h, e = np.histogram(y, bins=200, range=(np.quantile(y, 0.001) - 0.3, np.quantile(y, 0.999) + 0.3))
                a.plot(0.5 * (e[1:] + e[:-1]), h / h.sum() / np.diff(e)[0], color=col, ls=ls, lw=1.1, label=lab)
        a.set_title(f'f = {f:.2f}', loc='left')
        a.set_xlabel('y on PDUMP [mm]  (η_y = 70 mm)')
        a.grid(color='#eeeeea')
    axs[0].set_ylabel('density [1/mm]')
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle('dump-screen spectrum (vertical profile on PDUMP)', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(RES, 'scan_transport_spectra.png'), dpi=120)

    keys = ['IPWS1_e0', 'IPOTR2_e0', 'IPWS1_e1', 'IPWS1_e3', 'M4FF_dx', 'M5FF_dx', 'M1EX_dx', 'M3EX_dx', 'M1EX_Einf',
            'true_dE', 'fit_dx0', 'true_dx0', 'fit_dxp0', 'true_dxp0', 'PDUMP_sy']
    lines = ['f      model                     ' + ' '.join(f'{k:>10s}' for k in keys)]
    for f in F:
        for m, lab, *_ in MODELS:
            if f in out[m]:
                lines.append(f'{f:.2f}   {lab:25s} ' + ' '.join(f'{out[m][f].get(k, np.nan):10.3f}' for k in keys))
        lines.append('')
    txt = ('units: emittance um, dx um, energy MeV, dx0 um, dxp0 urad, PDUMP_sy mm; BPM dx and the fit are CSR - CSR off\n'
           + '\n'.join(lines))
    print(txt)
    open(os.path.join(RES, 'scan_transport.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
