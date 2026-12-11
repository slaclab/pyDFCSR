"""
Presentation figure from chicane_recipe_scan.json: for each chirp scale f, the free-structure 2D
theta scan (current recipe) and the autodiff tangents where available, with the slopes.
Writes benchmark_results/gpu_diff/chicane_recipe_scan.png.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'benchmark_results', 'gpu_diff')
THETA0 = 0.0483
data = json.load(open(os.path.join(OUT, 'chicane_recipe_scan.json')))
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
for a, f in zip(axs, (0.25, 1.0)):
    pts = sorted((e['d'], e['dE']) for e in data if e['mode'] == 'free' and abs(e['f'] - f) < 1e-9)
    x, y = (np.array(v) for v in zip(*pts))
    a.plot(100 * x, y, 'o-', color='#2a78d6', lw=2, ms=7, mec='white', mew=1.5,
           label='2D, each run with its own structure')
    i0 = int(np.argmin(np.abs(x)))
    fd = (y[i0 + 1] - y[i0 - 1]) / ((x[i0 + 1] - x[i0 - 1]) * THETA0)
    txt = [f'finite difference ±0.5%: {fd:+.3e} keV/rad']
    for e in (e for e in data if e['mode'] == 'grad' and abs(e['f'] - f) < 1e-9):
        span = np.array([-0.8, 0.8])
        a.plot(100 * e['d'] + span, e['dE'] + e['grad'] * THETA0 * span / 100, color='#A4001D', lw=3,
               label='2D autodiff tangent')
        txt.append(f'autodiff at θ(1{e["d"]:+.0%}): {e["grad"]:+.3e} keV/rad')
        if 'replay_fd' in e:
            txt.append(f'  (replayed structure: {e["replay_fd"]:+.3e})')
    a.text(0.03, 0.04, '\n'.join(txt), transform=a.transAxes, fontsize=11, va='bottom')
    a.set_xlabel('change of the bend angle θ [%]')
    a.set_ylabel('⟨ΔE⟩ [keV]')
    a.grid(color='#e6e6e6')
    a.legend(frameon=False, fontsize=11, loc='upper right')
    a.set_title(f'Chirp × {f:g} ({"near full compression" if f == 1 else "weak compression"})', loc='left',
                fontsize=13, weight='bold')
fig.suptitle('Benchmark chicane, current recipe (2dRp, 2e5 particles): autodiff vs free-structure scan', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'chicane_recipe_scan.png'), dpi=200)
print('written', os.path.join(OUT, 'chicane_recipe_scan.png'))
