"""
The BC20 chirp scan on Sergei's beam (progress_facet_bc20.md 13): 2D (recipe C3_m40), 2D without the
transverse force, 1D (d1_g: the 2D recipe's z smoothing) and Tao's 1D CSR (n_bin 1024, the 20k beam),
against the linear-chirp factor f (chirp.py).

    python scan_compare.py

Every pyDFCSR run is compared with its own CSR-off run (scan_off_f<f>, same 1M particles), every Tao run
with Tao's CSR-off run of the same 20k particles. Writes benchmark_results/facet_bc20/scan_chirp.txt and
scan_chirp.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import compare_1M as M
import compare_csr_runs as C
from slice_emittance import slices

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'facet_bc20')
GPU = os.path.join(RES, 'runs_gpu')
CPU = os.path.join(RES, 'runs')
F = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)
SEG = ('→ Q2ER', 'B2RE', 'drift + wiggler', 'B1RE')
MODELS = (('2d', '2D'), ('2dnoT', '2D, no transverse force'), ('1d', '1D'), ('tao', 'Tao 1D (20k, n_bin 1024)'))
COL = {'2d': '#4a3aa7', '2dnoT': '#2a78d6', '1d': '#eb6834', 'tao': '#898781', 'off': '#0b0b0b'}


def beam_stats(c, p0c):
    sl = slices(c, p0c)
    sp = (sl[:, 2] - sl[:, 1]) < 1e-6
    return dict(e0=C.emit_n(c, p0c, 0) * 1e6, e1=C.emit_n(c, p0c, 1) * 1e6, e3=C.emit_n(c, p0c, 3) * 1e6,
                sraw=sl[sp, 3].mean() * 1e6 if sp.any() else np.nan,
                scor=sl[sp, 4].mean() * 1e6 if sp.any() else np.nan,
                sz=c[4].std() * 1e6, ipk=C.peak_current(c[4])[0] / 1e3)


def pydfcsr(model, f):
    run = os.path.join(GPU, f'scan_{model}_f{f:.3f}.npz')
    off = os.path.join(GPU, f'scan_off_f{f:.3f}.npz')
    if not (os.path.exists(run) and os.path.exists(off)):
        return None
    d, o = np.load(run), np.load(off)
    p0c = float(d['p0c'])
    names = list(d['names'])
    k = [names.index(e) for e in M.ENDS]
    dE = (d['exit_mean'][:, 5] - o['exit_mean'][:, 5]) * p0c / 1e6
    cum = dE[k]
    out = dict(sec=np.diff(np.concatenate([[0.0], cum])), total=cum[-1], **beam_stats(d['coords_end'], p0c))
    out['rms'] = np.std((d['coords_end'][5] - o['coords_end'][5]) * p0c) / 1e6
    return out


def tao(f):
    run = os.path.join(CPU, f'tao_csr_nb1024_chirp{f:.3f}.npz')
    off = os.path.join(CPU, f'tao_off_chirp{f:.3f}.npz')
    if not (os.path.exists(run) and os.path.exists(off)):
        return None
    d, o = np.load(run), np.load(off)
    p0c = float(d['p0c'])
    names = list(d['names'])
    ends = [names.index('Q2ER'), names.index('B2RE#2'), names.index('B1RE') - 1, names.index('B1RE')]
    c, co = d['coords'], o['coords']
    dE = (c[:, 5].mean(1) - co[:, 5].mean(1)) * p0c / 1e6
    cum = dE[ends]
    out = dict(sec=np.diff(np.concatenate([[0.0], cum])), total=cum[-1], **beam_stats(c[-1, :6], p0c))
    out['rms'] = np.std((c[-1, 5] - co[-1, 5]) * p0c) / 1e6
    return out


def off_stats(f):
    off = os.path.join(GPU, f'scan_off_f{f:.3f}.npz')
    if not os.path.exists(off):
        return None
    o = np.load(off)
    return beam_stats(o['coords_end'], float(o['p0c']))


def main():
    R = {m: {f: (tao(f) if m == 'tao' else pydfcsr(m, f)) for f in F} for m, _ in MODELS}
    O = {f: off_stats(f) for f in F}
    lines = ['BC20 chirp scan, Sergei\'s beam: CSR-induced mean energy change per segment [MeV], rms dE [MeV],',
             'eps_nx at ENDBC20 (1st / 3rd order dispersion removed) [um], spike slice eps (raw / corrected) [um];',
             'CSR off: sigma_z [um] and peak current [kA] at ENDBC20', '']
    for f in F:
        o = O[f]
        lines.append(f'f = {f:.2f}' + (f'   CSR off: sigma_z {o["sz"]:.2f} um, I_pk {o["ipk"]:.1f} kA, eps_nx {o["e1"]:.2f} / '
                                       f'{o["e3"]:.2f}, spike slice {o["sraw"]:.1f} / {o["scor"]:.1f}' if o else ''))
        for m, lab in MODELS:
            r = R[m][f]
            if r is None:
                lines.append(f'  {lab:28s} (not done)')
                continue
            lines.append(f'  {lab:28s} ' + ' '.join(f'{v:+7.3f}' for v in r['sec']) + f'  total {r["total"]:+7.3f}  rms '
                         f'{r["rms"]:5.2f}  eps {r["e1"]:6.2f} / {r["e3"]:5.2f}  spike {r["sraw"]:5.1f} / {r["scor"]:4.1f}')
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(RES, 'scan_chirp.txt'), 'w').write(txt + '\n')

    fig, axs = plt.subplots(3, 3, figsize=(13, 10.5))
    seg_ax = (axs[0, 0], axs[0, 1], axs[0, 2], axs[1, 0])
    for j, name in enumerate(SEG):
        a = seg_ax[j]
        for m, lab in MODELS:
            pts = [(f, R[m][f]['sec'][j]) for f in F if R[m][f] is not None]
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, 'o-', color=COL[m], lw=1.6, ms=4, label=lab)
        a.set_title(f'{name}: ⟨ΔE⟩ [MeV]', loc='left')
        a.axhline(0, color='#e1e0d9', lw=0.8)
    for a, key, title in ((axs[1, 1], 'total', 'total ⟨ΔE⟩ [MeV]'), (axs[1, 2], 'e0', 'εnx, projected (nothing removed) [µm]'),
                          (axs[2, 0], 'e1', 'εnx, 1st-order dispersion removed [µm]'),
                          (axs[2, 1], 'e3', 'εnx, 3rd-order dispersion removed [µm]'),
                          (axs[2, 2], 'scor', 'spike slice ε, corrected [µm]')):
        for m, lab in MODELS:
            pts = [(f, R[m][f][key]) for f in F if R[m][f] is not None]
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, 'o-', color=COL[m], lw=1.6, ms=4, label=lab)
        if key != 'total':
            pts = [(f, O[f][key]) for f in F if O[f] is not None]
            if pts:
                x, y = zip(*pts)
                a.plot(x, y, 's--', color=COL['off'], lw=1.2, ms=3.5, label='CSR off')
        a.set_title(title, loc='left')
    for a in axs.flat:
        a.set_xlabel('chirp factor f = h / h₀  (h₀ = 78.0 m⁻¹)')
        a.grid(color='#eeeeea')
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    axs[1, 2].legend(frameon=False, fontsize=8)
    fig.suptitle("BC20 on Sergei's beam: CSR vs the initial linear chirp", x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(RES, 'scan_chirp.png'), dpi=130)
    print('wrote', os.path.join(RES, 'scan_chirp.png'))


if __name__ == '__main__':
    main()
