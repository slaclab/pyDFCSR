"""
The single-dipole transverse force of pyDFCSR against Stupakov's steady-state analytic result (PRAB 25, 014401
(2022), Eq. 42, with the flat-beam G(x) of Eq. 44: pyDFCSR's 2D beam has no vertical extent), progress_facet_bc20.md 14.

    python dipole_analytic.py <run> [<run> ...]

    F(u, x) = k Q kappa { lambda(u) [2 ln(sigma_z^(2/3) / (kappa^(1/3) sigma_x)) + 2 ln 2 - 2 + ln(3)/3 + G(x)]
                          + int_0^inf ln(zeta / sigma_z) [lambda'(u - zeta) / 3 - lambda'(u + zeta)] d zeta }
    G(x) = -1/(sqrt(2 pi) sigma_x) int exp(-x'^2 / (2 sigma_x^2)) ln((x - x')^2 / sigma_x^2) dx'

with k Q = 8.98755e3 * Q [C] the code's CSR scaling (F in MeV/m, as the wakes.h5 xkicks), lambda the normalised
Gaussian line density with the beam's sigma_z at the kick and x measured from the beam centre in the deposition
frame (xi), sigma_x its rms. Valid in steady state (several mm after the entrance for the local part, about a
formation length for the integral term) and for an untilted beam. Writes
benchmark_results/dipole_study/dipole_analytic_<run>.png and .txt.
"""
import glob
import os
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad

import run_dipole_study as DS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'benchmark_results', 'dipole_study')
Q = 1e-9
KQ = 8.98755e3 * Q


def G_flat(x, sx):
    f = lambda xp: np.exp(-xp ** 2 / (2 * sx ** 2)) * np.log((x - xp) ** 2 / sx ** 2)
    v = quad(f, -12 * sx, x, limit=400)[0] + quad(f, x, 12 * sx, limit=400)[0]
    return -v / (np.sqrt(2 * np.pi) * sx)


def F_analytic(u, x, sz, sx, kappa):
    lam = lambda v: np.exp(-v ** 2 / (2 * sz ** 2)) / (np.sqrt(2 * np.pi) * sz)
    dlam = lambda v: -v / sz ** 2 * lam(v)
    local = 2 * np.log(sz ** (2 / 3) / (kappa ** (1 / 3) * sx)) + 2 * np.log(2) - 2 + np.log(3) / 3 + G_flat(x, sx)
    integ = quad(lambda zt: np.log(zt / sz) * (dlam(u - zt) / 3 - dlam(u + zt)), 0, 12 * sz, limit=400)[0]
    return KQ * kappa * (lam(u) * local + integ)


def load(run):
    fw = sorted(glob.glob(os.path.join(RES, f'{run}-2*-wakes.h5')))[-1]
    fs = sorted(glob.glob(os.path.join(RES, f'{run}-2*-statistics.h5')))[-1]
    W = h5py.File(fw, 'r')
    S = h5py.File(fs, 'r')
    return W, S['step_positions'][()], S['sigma_x'][()], S['sigma_z'][()]


def main():
    for run in sys.argv[1:]:
        case = DS.RUNS[run]['case']
        R0 = DS.R0
        kappa = 1.0 / R0
        s0, L = 0.1, DS.CASES[case]['L']
        W, sp, sxs, szs = load(run)
        keys = sorted(W, key=lambda k: W[k].attrs['position'])
        pos = np.array([W[k].attrs['position'] for k in keys])
        inside = [k for k, p in zip(keys, pos) if s0 + 0.02 < p < s0 + L]
        picks = [inside[int(i)] for i in np.linspace(len(inside) * 0.25, len(inside) - 1, 3)]
        fig, axs = plt.subplots(2, 3, figsize=(16, 8))
        lines = [f'{run}: R = {R0} m, L = {L:.3f} m; code vs Stupakov Eq. 42 (flat beam), F in MeV/m']
        for j, k in enumerate(picks):
            g = W[k]
            s = float(g.attrs['position'])
            i = int(np.argmin(np.abs(sp - s)))
            sx, sz = float(sxs[i]), float(szs[i])
            z = g['z_axis'][()]
            xi = g['x_axis_transformed'][()]
            F = g['transverse/xkicks'][()]                # (n_xi, n_z)
            zc = z - np.average(z, weights=np.exp(-((z - z.mean()) / sz) ** 2 / 2))
            xc = xi - xi[np.argmin(np.abs(xi - np.median(xi)))]
            i0 = int(np.argmin(np.abs(xc)))
            ia = F_an_z = np.array([F_analytic(u, 0.0, sz, sx, kappa) for u in zc])
            a = axs[0, j]
            a.plot(zc * 1e6, F[i0], 'o', ms=3, color='#4a3aa7', label=f'pyDFCSR, ξ ≈ {xc[i0] * 1e6:.0f} µm')
            a.plot(zc * 1e6, ia, '-', color='#0b0b0b', lw=1.4, label='Stupakov Eq. 42, x = 0')
            for xs, col in ((sx, '#eb6834'), (-sx, '#1baf7a')):
                ix = int(np.argmin(np.abs(xc - xs)))
                a.plot(zc * 1e6, F[ix], 'o', ms=2.5, color=col, label=f'pyDFCSR, ξ ≈ {xc[ix] * 1e6:+.0f} µm')
                a.plot(zc * 1e6, [F_analytic(u, xc[ix], sz, sx, kappa) for u in zc], '-', color=col, lw=1.0)
            a.set_title(f's = {s:.3f} m ({(s - s0) / DS.LF:.2f} L_f into the bend), σx {sx * 1e6:.0f}, σz {sz * 1e6:.1f} µm',
                        loc='left', fontsize=9)
            a.set_xlabel('z − ⟨z⟩ [µm]')
            a.set_ylabel('F⊥ [MeV/m]')
            a.legend(fontsize=6.5, frameon=False)
            b = axs[1, j]
            iz = int(np.argmin(np.abs(zc)))
            b.plot(xc * 1e6, F[:, iz], 'o', ms=3, color='#4a3aa7', label='pyDFCSR, z ≈ 0')
            xx = np.linspace(xc.min(), xc.max(), 80)
            b.plot(xx * 1e6, [F_analytic(zc[iz], x, sz, sx, kappa) for x in xx], '-', color='k', label='Stupakov Eq. 42')
            b.set_xlabel('ξ − ξ_c [µm]')
            b.set_ylabel('F⊥ [MeV/m]')
            b.legend(fontsize=7, frameon=False)
            ratio = F[i0, iz] / F_analytic(zc[iz], 0.0, sz, sx, kappa)
            lines.append(f'  s = {s:.3f} m ({(s - s0) / DS.LF:.2f} L_f): sigma_x {sx * 1e6:.1f} um, sigma_z {sz * 1e6:.2f} um; '
                         f'F at the centre: code {F[i0, iz]:+.4f}, theory {F_analytic(zc[iz], 0.0, sz, sx, kappa):+.4f} MeV/m '
                         f'(ratio {ratio:.3f}); rms over the z row at x = 0: code {np.sqrt(np.mean(F[i0] ** 2)):.4f}, '
                         f'theory {np.sqrt(np.mean(ia ** 2)):.4f}')
        fig.suptitle(f'{run}: transverse force in the dipole, pyDFCSR (dots) vs Stupakov 2022 Eq. 42 steady state (lines)',
                     x=0.01, ha='left')
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(RES, f'dipole_analytic_{run}.png'), dpi=120)
        txt = '\n'.join(lines)
        print(txt)
        open(os.path.join(RES, f'dipole_analytic_{run}.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
