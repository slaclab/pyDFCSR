"""
BC20 chirp scan on Sergei's beam (progress_facet_bc20.md 13): beam properties at ENDBC20 against the chirp factor
f, for 2D, 2D without the transverse force, 1D, Tao 1D and CSR off.

    python scan_plots.py

Projected: peak current and its FWHM (0.5 um bins, smoothed over 1 bin), CSR-induced mean energy change, rms
energy spread, eps_nx with 0th..3rd order dispersion removed (x, px fitted as polynomials in delta). Slice
(0.5 um bins in each run's own final z): mean slice energy spread (linear z correlation within the slice
removed, charge-weighted over the slices holding 90% of the charge), and at the current peak: slice energy
spread, CSR-induced energy change of the peak slice, slice eps_nx (slice dispersion removed), slice current.
Writes benchmark_results/facet_bc20/scan_chirp_props.png, scan_chirp_props.txt and scan_current_profiles.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

import compare_csr_runs as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'facet_bc20')
GPU = os.path.join(RES, 'runs_gpu')
CPU = os.path.join(RES, 'runs')
F = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)
MODELS = (('2d', '2D', '#4a3aa7', '-'), ('2dnoT', '2D, no transverse force', '#2a78d6', '-'),
          ('1d', '1D', '#eb6834', '-'), ('tao', 'Tao 1D (20k particles)', '#898781', ':'),
          ('off', 'CSR off', '#0b0b0b', '--'))
ME, C0, Q = 0.51099895e6, 299792458.0, 1.6e-9
DZ = 0.5e-6


def beams(model, f):
    """(final coords, CSR-off final coords of the same particles, p0c), or None."""
    if model == 'tao':
        a, b = (os.path.join(CPU, f'tao_csr_nb1024_chirp{f:.3f}.npz'), os.path.join(CPU, f'tao_off_chirp{f:.3f}.npz'))
        if not (os.path.exists(a) and os.path.exists(b)):
            return None
        d, o = np.load(a), np.load(b)
        return d['coords'][-1, :6], o['coords'][-1, :6], float(d['p0c'])
    name = f'scan_{model}_f{f:.3f}' if model != 'off' else f'scan_off_f{f:.3f}'
    a, b = os.path.join(GPU, name + '.npz'), os.path.join(GPU, f'scan_off_f{f:.3f}.npz')
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    d, o = np.load(a), np.load(b)
    return d['coords_end'], o['coords_end'], float(d['p0c'])


def current(z):
    e = np.arange(z.min(), z.max() + DZ, DZ)
    h, _ = np.histogram(z, bins=e)
    I = gaussian_filter1d(h * Q / z.size / (DZ / C0), 1.0)
    return 0.5 * (e[1:] + e[:-1]), I


def props(c, co, p0c):
    x, px, z, d = c[0], c[1], c[4], c[5]
    E = (1 + d.mean()) * p0c
    zc, I = current(z)
    k = int(I.argmax())
    half = np.flatnonzero(I > I[k] / 2)
    out = dict(ipk=I[k] / 1e3, fwhm=(half[-1] - half[0] + 1) * DZ * 1e6, dE=(d.mean() - co[5].mean()) * p0c / 1e6,
               sE=d.std() * p0c / 1e6)
    for o in range(4):
        out[f'e{o}'] = C.emit_n(c, p0c, o) * 1e6
    # slices of DZ in the run's own final z
    edges = np.arange(z.min(), z.max() + DZ, DZ)
    idx = np.digitize(z, edges) - 1
    n = np.bincount(idx, minlength=edges.size)
    order = np.argsort(-n)
    keep = order[:np.searchsorted(np.cumsum(n[order]), 0.9 * z.size) + 1]
    sl = []
    for i in keep:
        m = idx == i
        if m.sum() < 50:
            continue
        zz, dd = z[m], d[m]
        r = dd - np.polyval(np.polyfit(zz, dd, 1), zz)
        sl.append((m.sum(), r.std()))
    w, s = np.array(sl).T
    out['sEslice'] = np.sum(w * s) / w.sum() * p0c / 1e3          # keV
    # the peak slice: the DZ bin at the current maximum
    m = np.abs(z - zc[k]) < DZ / 2
    zz, dd = z[m], d[m]
    r = dd - np.polyval(np.polyfit(zz, dd, 1), zz)
    out['sEpk'] = r.std() * p0c / 1e3                             # keV
    out['dEpk'] = (dd.mean() - co[5, m].mean()) * p0c / 1e6       # MeV
    cov = np.cov(np.stack([x[m], px[m], dd]))
    eta, etap = cov[0, 2] / cov[2, 2], cov[1, 2] / cov[2, 2]
    xr, pr = x[m] - eta * (dd - dd.mean()), px[m] - etap * (dd - dd.mean())
    out['epk'] = np.sqrt(max(np.linalg.det(np.cov(xr, pr)), 0.0)) * (1 + dd.mean()) * p0c / ME * 1e6
    out['Ipk_slice'] = m.sum() * Q / z.size / (DZ / C0) / 1e3
    out['_prof'] = (zc - zc[k], I)
    return out


def main():
    R = {m: {} for m, *_ in MODELS}
    for m, *_ in MODELS:
        for f in F:
            b = beams(m, f)
            if b is not None:
                R[m][f] = props(*b)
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
                a.plot(x, y, marker='o' if m != 'off' else 's', ls=ls, color=col, lw=1.6 if m != 'tao' else 1.2, ms=4, label=lab)
        a.set_title(t, loc='left', fontsize=10)
        a.set_xlabel('chirp factor f = h / h₀  (h₀ = 78.0 m⁻¹)', fontsize=8)
        a.grid(color='#eeeeea')
        for sp in ('top', 'right'):
            a.spines[sp].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("BC20 on Sergei's beam at ENDBC20 vs the initial linear chirp: projected and slice properties "
                 "(1M particles; Tao: the original 20k)", x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(RES, 'scan_chirp_props.png'), dpi=120)

    # current profiles around the peak
    fig, axs = plt.subplots(1, len(F), figsize=(3.0 * len(F), 3.4), sharey=True)
    for a, f in zip(axs, F):
        for m, lab, col, ls in MODELS:
            if f in R[m] and m != 'tao':
                zc, I = R[m][f]['_prof']
                a.plot(zc * 1e6, I / 1e3, color=col, ls=ls, lw=1.2, label=lab)
        a.set_xlim(-15, 15)
        a.set_title(f'f = {f:.2f}', loc='left')
        a.set_xlabel('z − z_peak [µm]')
        a.grid(color='#eeeeea')
    axs[0].set_ylabel('current [kA]')
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle('current profile at ENDBC20 around the peak (0.5 µm bins)', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(RES, 'scan_current_profiles.png'), dpi=120)

    keys = [k for k, _ in panels]
    lines = ['f      model                      ' + ' '.join(f'{k:>8s}' for k in keys)]
    for f in F:
        for m, lab, *_ in MODELS:
            if f in R[m]:
                lines.append(f'{f:.2f}   {lab:26s} ' + ' '.join(f'{R[m][f][k]:8.3f}' for k in keys))
        lines.append('')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(RES, 'scan_chirp_props.txt'), 'w').write(
        'units: ipk kA, fwhm um, dE MeV, sE MeV, e0-e3 um, sEslice keV, sEpk keV, dEpk MeV, epk um\n' + txt + '\n')
    print('wrote scan_chirp_props.png, scan_current_profiles.png, scan_chirp_props.txt')


if __name__ == '__main__':
    main()
