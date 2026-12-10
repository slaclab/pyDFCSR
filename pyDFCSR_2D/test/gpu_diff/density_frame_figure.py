"""
The co-moving density history, for talks: one snapshot of a tilted beam in a dipole (the state of
integrand_layout_figure.py: R = 10 m, sigma_z = 50 um, sigma_x = 10 um, dx/dz = 2, 200k particles,
s = 1.2 m), as the tracker holds it.
  (a) the particles in the lab frame (z, x) with lines of constant u and w of the co-moving frame:
      x = x_fit(z) + xi_bar + sigma_xi (u + g(w)), w = (z - z_bar)/sigma_z
  (b) the smoothed density rho on the fixed (u, w) grid
  (c) its analytic derivative d rho / d u (the +- lobes the integrand's main term cancels)
  (d) a cut at w = 0: the stored d rho/du against the finite difference of the stored rho
Also reports the cell width in x of the co-moving grid against a lab-aligned grid with the same count.

    python density_frame_figure.py
Writes benchmark_results/slides/density_frame.png (+ .txt).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv += ['--tau', '2']
import integrand_layout_figure as IL  # noqa: E402

OUT = os.path.join(HERE, '..', 'benchmark_results', 'slides')


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pyDFCSR_2D.deposit_smooth import _curv_g_vec
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    RED = '#A4001D'
    sim = IL.run_state()
    tr, b = sim.DF_tracker, sim.beam
    u, w = tr.u_grids, tr.w_grids
    rho, rho_u = np.asarray(tr.density), np.asarray(tr.density_u)
    sxi, sz, zb, xib = float(tr.sigma_xi), float(tr.sigma_z), float(tr.z_bar), float(tr.xi_bar)
    poly = np.asarray(tr.poly_coeffs)
    c2, c3, wl = float(tr.curv_c2), float(tr.curv_c3), float(tr.curv_zlim)

    def lab_x(uu, ww):
        zz = zb + ww * sz
        return np.polyval(poly, zz) + xib + sxi * (uu + _curv_g_vec(c2, c3, ww, wl)), zz

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw={'width_ratios': [1.25, 1, 1, 0.95]})
    # (a) lab frame with the co-moving grid
    a = ax[0]
    rng = np.random.default_rng(0)
    k = rng.choice(b.z.size, 15000, replace=False)
    win = np.abs(b.z - zb) < 60e-6
    kk = np.flatnonzero(win)
    kk = rng.choice(kk, min(6000, kk.size), replace=False)
    a.plot((b.z[kk] - zb) * 1e6, b.x[kk] * 1e6, '.', color='#555', ms=1.2, alpha=0.5)
    wl_ = np.linspace(tr.w_start, tr.w_end, 200)
    for uu in np.arange(-5, 5.1, 1.0):
        x_, z_ = lab_x(uu, wl_)
        a.plot((z_ - zb) * 1e6, x_ * 1e6, color=RED, lw=0.8 if uu else 1.8, alpha=0.9)
    ul_ = np.linspace(tr.u_start, tr.u_end, 50)
    for ww in np.arange(-5, 5.1, 1.0):
        x_, z_ = lab_x(ul_, np.full_like(ul_, ww))
        a.plot((z_ - zb) * 1e6, x_ * 1e6, color='#2a78d6', lw=0.8, alpha=0.9)
    a.set_xlim(-60, 60)
    xc = lab_x(0.0, np.array([-60e-6 / sz, 60e-6 / sz]))[0] * 1e6
    a.set_ylim(xc.min() - 90, xc.max() + 90)
    a.set_xlabel('z − z̄ [µm]')
    a.set_ylabel('x [µm]')
    a.text(0.03, 0.97, f'x cell: {sxi * tr.delta_u * 1e6:.2f} µm here vs\n{2 * tr.xlim * float(np.std(b.x)) / tr.xbins * 1e6:.1f} µm on a lab-aligned grid\n(same {tr.xbins} bins)',
           transform=a.transAxes, va='top', fontsize=10, color='#222')
    a.set_title('(a) Lab frame: particles and the\nco-moving grid (u red, w blue)', loc='left', fontsize=12, weight='bold')
    # (b) rho
    a = ax[1]
    im = a.imshow(rho.T, origin='lower', aspect='auto', extent=[u[0], u[-1], w[0], w[-1]], cmap='Reds')
    a.set_xlabel('u = (x − x̄(z)) / σξ')
    a.set_ylabel('w = (z − z̄) / σz')
    a.set_title('(b) ρ on the fixed (u, w) grid', loc='left', fontsize=12, weight='bold')
    a.set_xlim(-4, 4)
    a.set_ylim(-4, 4)
    # (c) d rho / du
    a = ax[2]
    vm = np.abs(rho_u).max()
    a.imshow(rho_u.T, origin='lower', aspect='auto', extent=[u[0], u[-1], w[0], w[-1]], cmap='RdBu_r', vmin=-vm, vmax=vm)
    a.set_xlabel('u')
    a.set_title('(c) ∂ρ/∂u, analytic: the ± lobes', loc='left', fontsize=12, weight='bold')
    a.set_xlim(-4, 4)
    a.set_ylim(-4, 4)
    # (d) consistency at w = 0
    a = ax[3]
    j = int(np.argmin(np.abs(w)))
    du = u[1] - u[0]
    r_ = rho[:, j]
    fd = np.full_like(r_, np.nan)                  # 4th-order central difference
    fd[2:-2] = (r_[:-4] - 8 * r_[1:-3] + 8 * r_[3:-1] - r_[4:]) / (12 * du)
    fd2 = np.gradient(r_, u)
    rel2 = np.max(np.abs(fd2[np.abs(u) < 3] - rho_u[np.abs(u) < 3, j])) / np.max(np.abs(rho_u[:, j]))
    a.plot(u, rho_u[:, j], color=RED, lw=2.2, label='stored ∂ρ/∂u')
    a.plot(u, fd, '--', color='k', lw=1.4, label='4th-order difference of stored ρ')
    a.set_xlim(-4, 4)
    a.set_xlabel('u (cut at w = 0)')
    a.legend(frameon=False, fontsize=10, loc='lower left')
    core = np.abs(u) < 3
    rel = np.max(np.abs(fd[core] - rho_u[core, j])) / np.max(np.abs(rho_u[:, j]))
    a.set_title(f'(d) consistent: max diff\n{rel:.1e} of the peak (|u| < 3)', loc='left', fontsize=12, weight='bold')
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'density_frame.png'), dpi=200)
    sx_proj = float(np.std(b.x))
    cell_cm = sxi * tr.delta_u
    cell_lab = 2 * tr.xlim * sx_proj / tr.xbins
    msg = (f'snapshot at t = {float(b.position):.3f} m: sigma_xi {sxi * 1e6:.2f} um, projected sigma_x {sx_proj * 1e6:.1f} um, '
           f'sigma_z {sz * 1e6:.1f} um, tilt {poly[0]:.3f}, curvature c2 {c2:.3e} c3 {c3:.3e}\n'
           f'grid {tr.xbins} x {tr.zbins}: x cell {cell_cm * 1e6:.3f} um co-moving vs {cell_lab * 1e6:.3f} um for a lab-aligned grid '
           f'over +-{tr.xlim} projected sigma_x ({cell_lab / cell_cm:.1f}x)\n'
           f'stored d rho/du vs differences of stored rho at w = 0: 4th order {rel:.2e}, 2nd order {rel2:.2e} of the peak\n')
    open(os.path.join(OUT, 'density_frame.txt'), 'w').write(msg)
    print(msg)


if __name__ == '__main__':
    main()
