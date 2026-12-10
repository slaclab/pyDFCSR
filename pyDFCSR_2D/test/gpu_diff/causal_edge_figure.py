"""
The causal edge, for talks: an observer in the drift after a bend exit; the slip
Delta(s') = (s - s') - |r(s) - r(s')| along the orbit, the retarded position z' = z - Delta of the
source, the bunch's extent in the history (the deposition window), where the code's band solve finds
a live band, and the causal edge layout (LayoutMixin._g_causal_edge) reports.

Lattice: 0.2 m drift, a sector dipole R = 10 m, L = 1 m, a 1.5 m drift; Gaussian beam sigma_z = 50 um,
20k particles, numba CSR2D run to D_OBS past the bend exit. The small-angle slip for a source an arc
length l before the exit seen from a distance d after it, Delta = l^3/(24 R^2) (l + 4d)/(l + d), is
drawn for comparison.

    python causal_edge_figure.py [--d 0.5]
Writes benchmark_results/slides/causal_edge.png (+ .txt).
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
D_OBS = float(sys.argv[sys.argv.index('--d') + 1]) if '--d' in sys.argv else 0.5
R, LB, LD0, LD1 = 10.0, 1.0, 0.2, 1.5


def run_state(n=20000):
    import torch
    from bmadx import Particle
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.beam_param import BeamFromParams
    tmp = tempfile.mkdtemp()
    f = D.config(tmp, n, 'coarse')['2d']
    cfg = yaml.safe_load(open(f))
    lat = {'step_size': 0.1,
           'D0': {'type': 'drift', 'L': LD0, 'nsep': 1},
           'B': {'type': 'dipole', 'L': LB, 'angle': LB / R, 'E1': 0.0, 'E2': 0.0, 'nsep': 1},
           'D1': {'type': 'drift', 'L': LD1, 'nsep': 1}}
    lf = cfg['input_lattice']['lattice_input_file']
    yaml.safe_dump(lat, open(lf, 'w'), sort_keys=False)
    gen = BeamFromParams(n, eps_x=1e-12, beta_x=100.0, eps_y=1e-12, beta_y=10.0, sigma_z=D.SIGZ,
                         sigma_pz=1e-7, device='cpu')
    with torch.no_grad():
        c = gen.beam().numpy()
    with contextlib.redirect_stdout(io.StringIO()):
        sim = CSR2D(input_file=f)
        p = sim.beam.particle
        sim.beam.particle = Particle(*c, p.s, p.p0c, p.mc2)
        sim.beam.update_status()
        sim.run(stop_time=LD0 + LB + D_OBS)
    return sim


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 13, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                         'axes.spines.right': False, 'mathtext.fontset': 'cm'})
    RED, ORANGE, GREY, BLUE = '#A4001D', '#E17000', '#888888', '#2a78d6'
    sim = run_state()
    b, tr = sim.beam, sim.DF_tracker
    t = float(b.position)
    z = float(np.mean(b.z))
    s, x = t + z, float(np.mean(b.x))
    exit_s = LD0 + LB
    d = s - exit_s
    sp = np.linspace(LD0 - 0.1, s - 1e-4, 4000)
    X0s, Y0s, nxs, nys, _, _ = (v[0] for v in sim._lattice_vectors(np.array([s])))
    X0p, Y0p, _, _, _, _ = sim._lattice_vectors(sp)
    chord = np.hypot(X0s + x * nxs - X0p, Y0s + x * nys - Y0p)
    delta = (s - sp) - chord
    zret = z - delta
    z_tail = float(tr.z_bar) + float(tr.w_start) * float(tr.sigma_z)      # the deposition window
    z_head = float(tr.z_bar) + float(tr.w_end) * float(tr.sigma_z)
    bands = sim._retarded_xi_bands(s, x, t, sp, n_iter=12, scale_bands=True)
    live = np.zeros(sp.size, dtype=bool)
    for lo, hi in bands:
        live |= np.asarray(hi) > np.asarray(lo)
    sp_live = sp[live]
    edge_scan = float(sp_live.min()) if sp_live.size else np.nan
    # the code's own causal edge (64-point scan), over the far range down to the bend entrance
    edge_code = sim._causal_edge(s, x, t, LD0, exit_s)
    # small-angle slip for a source in the bend, an arc length l before the exit
    inb = (sp > LD0) & (sp < exit_s)
    l = exit_s - sp[inb]
    delta_an = l ** 3 / (24 * R ** 2) * (l + 4 * d) / (l + d)
    rel = np.max(np.abs(delta_an[l > 0.05] - delta[inb][l > 0.05]) / delta[inb][l > 0.05])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1, 1.35]})
    # geometry
    ss = np.linspace(0, s + 0.05, 600)
    Xo, Yo = sim._lattice_vectors(ss)[:2]
    ax0.plot(Xo, Yo * 1e3, color=GREY, lw=2)
    mb = (ss > LD0) & (ss < exit_s)
    ax0.plot(Xo[mb], Yo[mb] * 1e3, color=RED, lw=3.5, label='dipole')
    s_src = exit_s - 0.6
    Xs, Ys = (v[0] for v in sim._lattice_vectors(np.array([s_src]))[:2])
    ax0.plot([Xs, X0s], [Ys * 1e3, Y0s * 1e3], '--', color=ORANGE, lw=2, label='light path (chord)')
    ax0.plot([Xs], [Ys * 1e3], 'o', color=ORANGE, ms=8)
    ax0.plot([X0s], [Y0s * 1e3], 'o', color='k', ms=8)
    ax0.annotate("source s′", (Xs, Ys * 1e3), xytext=(-10, 14), textcoords='offset points', fontsize=12, ha='right')
    ax0.annotate("observer s", (X0s, Y0s * 1e3), xytext=(-95, 4), textcoords='offset points', fontsize=12)
    ax0.set_xlabel('X [m]')
    ax0.set_ylabel('Y [mm]')
    ax0.set_title('Arc vs chord: the bunch takes the arc,\nthe field the chord', loc='left', fontsize=13, weight='bold')
    ax0.legend(frameon=False, fontsize=11, loc='upper left')
    # slip and retarded z
    ax1.axhspan(z_tail * 1e6, z_head * 1e6, color='#F5DDE1', label='bunch extent in the history')
    ax1.plot(sp, zret * 1e6, color=RED, lw=2.5, label="retarded source position z′ = z − Δ(s′)")
    ax1.plot(sp[inb], (z - delta_an) * 1e6, ':', color='k', lw=1.8, label='small-angle formula')
    ax1.axvspan(LD0, exit_s, color='#F2F2F2', zorder=0)
    ax1.text(LD0 + 0.02, z_head * 1e6 + 40, 'dipole', color=GREY, fontsize=12)
    ax1.axvline(edge_code, color=ORANGE, lw=2.5)
    ax1.annotate(f'causal edge s′_c = {edge_code:.3f} m', (edge_code, z_tail * 1e6), xytext=(8, -40),
                 textcoords='offset points', color=ORANGE, fontsize=12, weight='bold')
    ax1.fill_between(sp, -2000, -1950, where=live, color=BLUE, step='mid')
    ax1.text(sp[live].min() if live.any() else exit_s, -1930, 'band solve finds the beam', color=BLUE, fontsize=11)
    ax1.set_ylim(-2000, max(400, z_head * 1e6 + 150))
    ax1.set_xlim(LD0 - 0.05, s)
    ax1.set_xlabel("source position s′ along the orbit [m]")
    ax1.set_ylabel("z [µm]")
    ax1.set_title(f'Observer {d:.2f} m past the exit: retarded source position', loc='left', fontsize=13, weight='bold')
    ax1.text(LD0 + 0.03, -1250, 'z′ behind the bunch tail:\nno charge, integrand ≡ 0', color=RED, fontsize=12)
    ax1.legend(frameon=False, fontsize=11, loc='lower right', bbox_to_anchor=(1.0, 0.08))
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'causal_edge.png'), dpi=200)
    msg = (f's {s:.4f} m (d = {d:.3f} m past the exit), z {z * 1e6:.2f} um, bunch window [{z_tail * 1e6:.1f}, {z_head * 1e6:.1f}] um\n'
           f'causal edge: code (64-point scan) {edge_code:.4f} m, dense live scan {edge_scan:.4f} m\n'
           f'small-angle slip formula vs the orbit geometry: max rel. difference {rel:.2e} (l > 5 cm)\n')
    open(os.path.join(OUT, 'causal_edge.txt'), 'w').write(msg)
    print(msg)


if __name__ == '__main__':
    main()
