"""
Figures for the progress slides (2026-11-30). Every number is copied from the logs named in the
comments (docs/progress_gpu.md, docs/DFCSR_2D_methods.md, docs/progress_facet_bc20.md).
Writes benchmark_results/slides/*.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmark_results', 'slides')
os.makedirs(OUT, exist_ok=True)
B, O, A, Y = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, MUTED, GRID = '#222', '#666', '#e6e6e6'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': INK, 'axes.titlesize': 14, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'legend.frameon': False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- algorithm: speed and convergence
def fig_algo():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1, 1.15]})
    # speed-ups (DFCSR_2D_methods 9.4/9.5, progress_facet_bc20 9d, CLAUDE.md MPI note)
    items = [('Error-based x′ refinement\n(BC20 run, 6 ranks: 6.0 h → 2.6 h)', 2.3),
             ('1D-guided kick placement\n(BC20: 440 → 220 kicks)', 2.0),
             ('MPI transport (libfabric tcp)\n(3 ranks: 48 → 31 s)', 48 / 31),
             ('Fused numba integrand\n(per wake point 110 → 80 ms)', 110 / 80)]
    a = ax[0]
    y = range(len(items))[::-1]
    a.barh(list(y), [v for _, v in items], color=B, height=0.55)
    for yi, (lab, v) in zip(y, items):
        a.text(v + 0.04, yi, f'{v:.1f}×', va='center', color=INK, fontsize=13)
    a.set_yticks(list(y)); a.set_yticklabels([l for l, _ in items], fontsize=11.5)
    a.set_xlim(0, 2.8); a.set_xlabel('speed-up (same accuracy)')
    a.axvline(1, color='#bbb', lw=1)
    a.set_title('Speed')
    # convergence: error or sensitivity before -> after
    conv = [('CSR of a 4 µm spike (BC20)\nrms grid → beam-frame window', 51, 2),
            ('Change from n_fl 1 → 6\n(causal regions in the drift)', 11.8, 0.9),
            ('First-bend wake vs 1D (chicane B1)\nno history → straight prehistory', 70, 7),
            ('Wake error from a 2% halo\nhard grid edge → tapered edge', 2.0, 0.1)]
    a = ax[1]
    y = list(range(len(conv)))[::-1]
    for yi, (lab, b, f) in zip(y, conv):
        a.plot([f, b], [yi, yi], color='#bbb', lw=2, zorder=1)
        a.scatter([b], [yi], s=110, color=O, zorder=2, edgecolor='white', lw=2)
        a.scatter([f], [yi], s=110, color=A, zorder=2, edgecolor='white', lw=2)
        a.text(b * 1.25, yi, f'{b:g}%', va='center', color=INK, fontsize=12)
        a.text(f / 1.25, yi, f'{f:g}%', va='center', ha='right', color=INK, fontsize=12)
    a.set_xscale('log'); a.set_xlim(0.015, 400)
    a.set_yticks(y); a.set_yticklabels([l for l, _, _ in conv], fontsize=11.5)
    a.set_xlabel('error or parameter sensitivity [%]  (log scale)')
    a.scatter([], [], s=90, color=O, label='before'); a.scatter([], [], s=90, color=A, label='now')
    a.legend(loc='lower right', fontsize=12)
    a.set_title('Convergence / accuracy')
    a.grid(axis='x', color=GRID)
    save(fig, 'algo_speed_convergence.png')


# ---------------------------------------------------------------- GPU run times
def fig_gpu():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'width_ratios': [1.25, 1]})
    a = ax[0]
    # progress_gpu 12 (measured), 14-16 (first 20 m profile -> ~30 min estimate), A100/H100 estimate
    rows = [('Mac (Apple Silicon), numba, 6 MPI ranks', 156, True),
            ('RTX 5000 Ada, 1 GPU (28 Nov)', 44.2, True),
            ('RTX 5000 Ada, + device deposit/kick', 30, False),
            ('1 × A100 / H100', 17, False),
            ('4–8 × A100 / H100', 10, False)]
    y = list(range(len(rows)))[::-1]
    for yi, (lab, v, meas) in zip(y, rows):
        a.barh(yi, v, color=B if meas else '#a9c9f0', height=0.55,
               hatch=None if meas else '//', edgecolor='white' if meas else B, lw=0)
        a.text(v + 2, yi, f'{v:.0f} min' + ('' if meas else '  (estimate)'), va='center', fontsize=12.5)
    a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=12)
    a.set_xlim(0, 200); a.set_xlabel('wall time [min]')
    a.set_title('Full BC20 run, 1e6 particles, 315 kicks')
    a = ax[1]
    # progress_gpu 6: chicane wake mesh (192 points) evaluation
    rows = [('numba, 1 CPU core', 1.6), ('torch, CUDA', 0.4), ('torch, CUDA, compiled', 0.04)]
    y = list(range(len(rows)))[::-1]
    a.barh(y, [r[1] for r in rows], color=[MUTED, '#86b6ef', B], height=0.55)
    for yi, (lab, v) in zip(y, rows):
        a.text(v * 1.15, yi, f'{v:g} s', va='center', fontsize=12.5)
    a.set_xscale('log'); a.set_xlim(0.02, 6)
    a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=12)
    a.set_xlabel('integrand evaluation [s], log scale')
    a.set_title('One wake mesh (192 points)')
    save(fig, 'gpu_times.png')


# ---------------------------------------------------------------- AD vs finite differences
def fig_adfd():
    # progress_gpu 3 (2D), 7 (chicane GPU), 13 (1D); h = smallest step before round-off
    rows = [('2D', 'initial coordinates (6×20k)', 2.4e-7),
            ('2D', 'bend angle (tracking + CSR geometry)', 3.2e-6),
            ('2D', 'quadrupole K1', 6.1e-7),
            ('2D', 'sextupole K2', 4.5e-5),
            ('2D', 'chicane: angle θ of all 4 bends', 1.9e-5),
            ('2D', 'dipole: σz, θ, σx (this check)', 5e-6),
            ('1D', 'bend angle', 1.6e-7),
            ('1D', 'chirp', 9.3e-8),
            ('1D', 'bunch length (z_scale)', 2.1e-5),
            ('1D', 'current-profile knot', 1.5e-5)]
    fig, a = plt.subplots(figsize=(11, 5.2))
    y = list(range(len(rows)))[::-1]
    for yi, (m, lab, v) in zip(y, rows):
        a.barh(yi, v, color=B if m == '2D' else A, height=0.6, left=1e-9)
        a.text(v * 1.3, yi, f'{v:.0e}' if m != '2D' or 'dipole' not in lab else '< 1e-5', va='center', fontsize=12)
    a.set_xscale('log'); a.set_xlim(1e-9, 1e-2)
    a.set_yticks(y); a.set_yticklabels([f'{m}  {lab}' for m, lab, _ in rows], fontsize=12)
    a.axvline(1e-4, color='#bbb', lw=1, ls='--')
    a.text(1.1e-4, len(rows) - 0.6, 'test tolerance 1e-4', color=MUTED, fontsize=11)
    a.set_xlabel('|AD − FD| / |FD|   (central differences, structure replayed)')
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=B, label='2D (CSR2DDiff)'), Patch(color=A, label='1D (CSR1DDiff)')],
             loc='lower right', fontsize=12)
    a.set_title('Autodiff gradients = finite differences of the same simulation')
    save(fig, 'ad_vs_fd.png')


# ---------------------------------------------------------------- AD vs analytic
def fig_dipole():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1.15, 1]})
    # progress_gpu 17, sigma_x = 10 um, mid preset, 50k
    exact = {'σz': -4 / 3, 'θ': 2 / 3}
    vals = {'2D autodiff': {'σz': -1.34051, 'θ': 0.67285},
            '2D scan of runs': {'σz': -1.33337, 'θ': 0.67686},
            '1D autodiff': {'σz': -1.32315, 'θ': 0.66642}}
    cols = {'2D autodiff': B, '2D scan of runs': '#86b6ef', '1D autodiff': A}
    a = ax[0]
    w = 0.25
    for j, (k, d) in enumerate(vals.items()):
        dev = [100 * (d[p] / exact[p] - 1) for p in exact]
        xs = [i + (j - 1) * w for i in range(2)]
        a.bar(xs, dev, width=w * 0.9, color=cols[k], label=k)
        for xi, v in zip(xs, dev):
            a.text(xi, v + (0.06 if v >= 0 else -0.06), f'{v:+.2f}', ha='center',
                   va='bottom' if v >= 0 else 'top', fontsize=11)
    a.axhline(0, color=INK, lw=1)
    a.set_xticks([0, 1]); a.set_xticklabels(['d ln W / d ln σz\n(exact −4/3)', 'd ln W / d ln θ\n(exact +2/3)'])
    a.set_ylim(-2.2, 2.2); a.set_ylabel('deviation from analytic [%]')
    a.legend(fontsize=11, loc='lower left', ncol=1)
    a.set_title('Gradients vs steady-state theory (σx = 10 µm)')
    a.grid(axis='y', color=GRID)
    a = ax[1]
    # progress_gpu 20: parallel beams (beta = 100 m), 0.1 nC
    sx = [0.32, 1, 3.2, 10]
    a.axhline(1.0, color='#999', lw=1.2, ls='--')
    a.text(0.33, 1.006, 'analytic', color=MUTED, fontsize=11)
    a.plot(sx, [0.730, 0.776, 0.920, 0.988], color=O, lw=2.2, marker='o', ms=9, mec='white', mew=2,
           label='σδ = 1e-5: beam expands (dispersion)')
    a.plot(sx[:3], [0.826, 0.977, 0.9998], color=B, lw=2.2, marker='o', ms=9, mec='white', mew=2,
           label='σδ = 1e-7')
    a.scatter([0.32], [0.9977], s=110, color=B, marker='*', zorder=3, label='σδ = 1e-7, 0.01 nC (no expansion)')
    a.set_xscale('log'); a.set_ylim(0.7, 1.04)
    a.set_xlabel('beam width σx [µm]')
    a.set_ylabel('2D ⟨W⟩ / analytic')
    a.legend(fontsize=10, loc='lower right')
    a.set_title('Thin beams: lower loss only if the beam expands')
    a.grid(axis='y', color=GRID)
    save(fig, 'ad_vs_analytic.png')


if __name__ == '__main__':
    fig_algo(); fig_gpu(); fig_adfd(); fig_dipole()
    print('written to', os.path.abspath(OUT))
