"""
The centrepiece figure for talks: what the 2D CSR integrand looks like in the (x', s') source plane
for one observer, and where the band-localised quadrature puts its nodes.

Case: the dipole of dipole_physics.py (R = 10 m, 2 m bend after a 0.2 m drift), a Gaussian beam of
sigma_z = 50 um, sigma_x = 10 um, tilted in x-z (x += tau z), 200k particles, numba CSR2D run to
s = STOP inside the bend. The observer is the beam centre. Panels:
  (a) the whole s' range of the layout: every region's bands (where the nodes go) in the plane,
      against the light-cone geometry; log axis in u = s - s'
  (b) the near region, brute-force map of the longitudinal integrand with the layout's nodes on top
  (c) one s' column across a band: the +- lobes, the node positions, the cancellation factor
  (d) node budget: the layout against a uniform grid at the layout's finest cells

    python integrand_layout_figure.py [--tau 0.5] [--stop 1.2]
Writes benchmark_results/slides/integrand_layout.png and a .txt with the numbers.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dipole_physics as D  # noqa: E402

OUT = os.path.join(HERE, '..', 'benchmark_results', 'slides')
TAU = float(sys.argv[sys.argv.index('--tau') + 1]) if '--tau' in sys.argv else 0.5
STOP = float(sys.argv[sys.argv.index('--stop') + 1]) if '--stop' in sys.argv else 1.2


def run_state(n=200000):
    import torch
    from bmadx import Particle
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.beam_param import BeamFromParams
    sx = 10e-6
    gen = BeamFromParams(n, eps_x=1e-12, beta_x=sx ** 2 / 1e-12, eps_y=1e-12, beta_y=10.0,
                         sigma_z=D.SIGZ, sigma_pz=1e-7, device='cpu')
    with torch.no_grad():
        c = gen.beam().numpy()
    c[0] = c[0] + TAU * c[4]                       # x-z tilt
    tmp = tempfile.mkdtemp()
    f = D.config(tmp, n, 'mid')['2d']
    with contextlib.redirect_stdout(io.StringIO()):
        sim = CSR2D(input_file=f)
        p = sim.beam.particle
        sim.beam.particle = Particle(*c, p.s, p.p0c, p.mc2)
        sim.beam.update_status()
        sim.run(stop_time=STOP)
    return sim


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm
    os.makedirs(OUT, exist_ok=True)
    sim = run_state()
    b = sim.beam
    t = float(b.position)
    s_obs = t + float(np.mean(b.z))
    x_obs = float(np.mean(b.x))
    lay = sim.wake_layout(s_obs, x_obs)
    regs = lay['regions']
    names = ['far', 'near'] + [f'extra {k}' for k in range(len(regs) - 2)]
    nx = sim.integration_params.xbins
    sxi = float(sim.DF_tracker.sigma_xi)
    log = []

    # ---- node lists per region
    nodes = []
    for reg in regs:
        sp = np.asarray(reg['sp'])
        cols = []
        for lo, hi in reg['bands']:
            lo, hi = np.asarray(lo), np.asarray(hi)
            live = hi > lo
            cols.append((sp[live], lo[live], hi[live]))
        nodes.append(cols)
    n_nodes = sum(c[0].size * nx for reg in nodes for c in reg)
    patch = lay['patch']
    n_patch = sim.integration_params.near_patch_nr * sim.integration_params.near_patch_nphi if patch is not None else 0

    fig = plt.figure(figsize=(16, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0], hspace=0.34, wspace=0.3)
    B, O, A = '#2a78d6', '#eb6834', '#1baf7a'

    # (a) all regions in (u = s - s', x' - x), log u
    ax = fig.add_subplot(gs[0, 0:2])
    cols_c = [B, O, A, '#eda100', '#e87ba4']
    for k, (reg, nm) in enumerate(zip(nodes, names)):
        for sp, lo, hi in reg:
            u = s_obs - sp
            m = u > 0
            if m.any():
                ax.fill_between(u[m], (lo[m] - x_obs) * 1e3, (hi[m] - x_obs) * 1e3, color=cols_c[k % 5], alpha=0.85, lw=0,
                                label=nm if sp is reg[0][0] else None)
    ax.set_xscale('log')
    ax.set_xlabel("u = s − s′  [m]  (distance behind the observer along the orbit)")
    ax.set_ylabel("x′ − x  [mm]")
    ax.set_title("(a) Where the retarded integrand lives: the x′ bands of every s′ region", loc='left', fontsize=12, weight='bold')
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), fontsize=10, frameon=False, loc='lower left')
    ax.grid(color='#eee')

    # (b) near region: brute-force map with nodes
    near = nodes[1]
    sp_all = np.concatenate([c[0] for c in near])
    lo_all = np.concatenate([c[1] for c in near])
    hi_all = np.concatenate([c[2] for c in near])
    u_all = s_obs - sp_all
    win = (u_all > 0) & (u_all < np.quantile(u_all[u_all > 0], 0.6))
    u0, u1 = max(u_all[win].min(), 1e-7), u_all[win].max()
    x0, x1 = (lo_all[win] - x_obs).min(), (hi_all[win] - x_obs).max()
    pad = 0.15 * (x1 - x0)
    U = np.geomspace(u0, u1, 700)
    Xp = np.linspace(x0 - pad, x1 + pad, 900)
    SP, XP = np.meshgrid(s_obs - U, x_obs + Xp, indexing='ij')
    gz, _ = sim.get_CSR_integrand(s_obs, x_obs, t, SP, XP)
    gz = np.asarray(gz)
    ax = fig.add_subplot(gs[1, 0:2])
    vmax = np.nanmax(np.abs(gz))
    pc = ax.pcolormesh(U, Xp * 1e6, gz.T, cmap='RdBu_r', norm=SymLogNorm(linthresh=vmax * 1e-3, vmin=-vmax, vmax=vmax), shading='auto')
    for sp, lo, hi in near:
        u = s_obs - sp
        m = (u >= u0) & (u <= u1)
        ax.plot(u[m], (lo[m] - x_obs) * 1e6, color='k', lw=0.8)
        ax.plot(u[m], (hi[m] - x_obs) * 1e6, color='k', lw=0.8)
        jj = np.flatnonzero(m)[::max(1, m.sum() // 40)]
        for j in jj:
            xs = lo[j] + np.linspace(0, 1, nx)[::max(1, nx // 25)] * (hi[j] - lo[j])
            ax.plot(np.full(xs.size, u[j]), (xs - x_obs) * 1e6, '.', color='k', ms=1.6)
    ax.set_xscale('log')
    ax.set_xlim(u0, u1)
    ax.set_xlabel("u = s − s′  [m]")
    ax.set_ylabel("x′ − x  [µm]")
    ax.set_title("(b) Near region: longitudinal integrand (brute force) and the quadrature nodes (dots, band edges)",
                 loc='left', fontsize=12, weight='bold')
    cb = fig.colorbar(pc, ax=ax, pad=0.01)
    cb.set_label('integrand (symlog)')

    # (c) one column across a band
    # the column with the strongest cancellation among the columns behind the observer in the window
    best = None
    for j in np.flatnonzero(win)[::max(1, win.sum() // 60)]:
        xx = np.linspace(lo_all[j], hi_all[j], 2001)
        g = np.asarray(sim.get_CSR_integrand(s_obs, x_obs, t, np.full(xx.size, sp_all[j]), xx)[0])
        c = np.trapz(np.abs(g), xx) / max(abs(np.trapz(g, xx)), 1e-300)
        if best is None or c > best[0]:
            best = (c, j)
    C, j = best
    lo_j, hi_j, sp_j = lo_all[j], hi_all[j], sp_all[j]
    xx = np.linspace(lo_j - 0.3 * (hi_j - lo_j), hi_j + 0.3 * (hi_j - lo_j), 4001)
    gzc, _ = sim.get_CSR_integrand(s_obs, x_obs, t, np.full(xx.size, sp_j), xx)
    gzc = np.asarray(gzc)
    xn = lo_j + np.linspace(0, 1, nx) * (hi_j - lo_j)
    gzn, _ = sim.get_CSR_integrand(s_obs, x_obs, t, np.full(nx, sp_j), xn)
    ax = fig.add_subplot(gs[0, 2])
    ax.axvspan((lo_j - x_obs) * 1e6, (hi_j - x_obs) * 1e6, color='#eef4fc')
    ax.plot((xx - x_obs) * 1e6, gzc, color=B, lw=1.6)
    ax.plot((xn - x_obs) * 1e6, np.asarray(gzn), '.', color='k', ms=2.5)
    ax.axhline(0, color='#999', lw=0.8)
    ax.set_xlabel("x′ − x  [µm]")
    ax.set_title(f"(c) One column (u = {s_obs - sp_j:.2g} m): ± lobes,\n cancellation C = Σ|f| / |Σf| = {C:.0f}",
                 loc='left', fontsize=12, weight='bold')
    ax.text(0.02, 0.04, f'{nx} x′ nodes in the band (dots)', transform=ax.transAxes, fontsize=10, color='#444')

    # (d) node budget
    du_min = np.min(np.diff(np.unique(np.concatenate([c[0] for reg in nodes for c in reg]))))
    dx_min = min(((hi - lo) / (nx - 1)).min() for reg in nodes for (_, lo, hi) in reg if lo.size)
    s_lo = min(c[0].min() for reg in nodes for c in reg if c[0].size)
    s_hi = max(c[0].max() for reg in nodes for c in reg if c[0].size)
    x_lo = min(c[1].min() for reg in nodes for c in reg if c[0].size)
    x_hi = max(c[2].max() for reg in nodes for c in reg if c[0].size)
    n_uniform = (s_hi - s_lo) / du_min * (x_hi - x_lo) / dx_min
    ax = fig.add_subplot(gs[1, 2])
    labels = ['band-localised\nlayout', 'uniform grid at the\nlayout\'s finest cells']
    vals = [n_nodes + n_patch, n_uniform]
    ax.barh([1, 0], vals, color=[B, '#999'], height=0.55)
    for yv, v in zip([1, 0], vals):
        ax.text(v * 1.3, yv, f'{v:.2g}', va='center', fontsize=12)
    ax.set_xscale('log')
    ax.set_xlim(1e3, max(vals) * 50)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel('integrand evaluations per wake point')
    ax.set_title(f"(d) Node budget: {n_uniform / (n_nodes + n_patch):.0e}× fewer", loc='left', fontsize=12, weight='bold')
    for sp_ in ('top', 'right'):
        for a in fig.axes:
            a.spines[sp_].set_visible(False)
    fig.suptitle(f'One observer at s = {s_obs:.3f} m in a dipole (R = 10 m), Gaussian beam σz = 50 µm, tilt dx/dz = {TAU:g}, '
                 f'σξ = {sxi * 1e6:.1f} µm', fontsize=13, y=0.995)
    fig.savefig(os.path.join(OUT, f'integrand_layout_tau{TAU:g}.png'), dpi=170, bbox_inches='tight')
    log += [f's_obs {s_obs:.5f} x_obs {x_obs:.3e} t {t:.5f} sigma_xi {sxi:.3e} tau {TAU}',
            f'regions {len(regs)}: ' + ', '.join(f'{nm}: {sum(c[0].size for c in reg)} live columns' for nm, reg in zip(names, nodes)),
            f'layout nodes {n_nodes} + patch {n_patch}; uniform grid at finest cells {n_uniform:.3e}; ratio {n_uniform / (n_nodes + n_patch):.3e}',
            f'cancellation C at the shown column (u = {s_obs - sp_j:.3e} m): {C:.1f}']
    open(os.path.join(OUT, f'integrand_layout_tau{TAU:g}.txt'), 'w').write('\n'.join(log) + '\n')
    print('\n'.join(log))


if __name__ == '__main__':
    main()
