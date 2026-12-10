"""
How the history is interpolated, for talks: an illustration with two Gaussian snapshots of a beam
whose tilt changes between them (exaggerated: dx/dz 1 -> 2), using the code's rule
(frame_blend 'orient', interp3D / torch_backend.interp):
  - the frame is blended in time: centroids and second moments linearly (tau = cov / var_z),
    the widths sigma_xi, sigma_z log-linearly;
  - the query point (x', z') is mapped to (u, w) of the blended frame;
  - both snapshots' fixed grids are read at that same (u, w) (cubic B-spline, 4 x 4 taps) and the two
    values are blended linearly in t.
Panels: (a) the two snapshots and the blended frame with the query point; (b) a snapshot's fixed grid
with the 4x4 stencil; (c) blending the lab-frame fields at a = 0.5 (ghosting); (d) the frame blend.

    python interp_frame_figure.py
Writes benchmark_results/slides/interp_frame.png.
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmark_results', 'slides')

# two snapshots: tilt, slice width, bunch length, centroid (m)
SNAP = [dict(tau=1.0, sxi=10e-6, sz=50e-6, zb=0.0, xb=0.0),
        dict(tau=2.0, sxi=12e-6, sz=40e-6, zb=5e-6, xb=10e-6)]
A = 0.5                       # interpolation weight a = (t - t_k) / (t_k+1 - t_k)


def moments(sn):
    var_z = sn['sz'] ** 2
    cov = sn['tau'] * var_z
    return dict(var_z=var_z, cov=cov, zb=sn['zb'], xb=sn['xb'])


def blended_frame(a):
    m0, m1 = moments(SNAP[0]), moments(SNAP[1])
    lin = lambda k: (1 - a) * m0[k] + a * m1[k]
    loglin = lambda k: np.exp((1 - a) * np.log(SNAP[0][k]) + a * np.log(SNAP[1][k]))
    var_z, cov = lin('var_z'), lin('cov')
    return dict(tau=cov / var_z, zb=lin('zb'), xb=lin('xb'), sxi=loglin('sxi'), sz=loglin('sz'))


def to_uw(fr, x, z):
    w = (z - fr['zb']) / fr['sz']
    u = (x - fr['xb'] - fr['tau'] * (z - fr['zb'])) / fr['sxi']
    return u, w


def F(u, w):
    """The normalised density each snapshot stores on its fixed grid (here a unit Gaussian)."""
    return np.exp(-0.5 * (u * u + w * w)) / (2 * np.pi)


def lab_density(fr, x, z):
    u, w = to_uw(fr, x, z)
    return F(u, w) / (fr['sxi'] * fr['sz'])


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    RED, BLUE, ORANGE, GREY = '#A4001D', '#2a78d6', '#E17000', '#777777'
    z = np.linspace(-160e-6, 160e-6, 500)
    x = np.linspace(-330e-6, 330e-6, 500)
    Z, X = np.meshgrid(z, x)
    fk = [dict(SNAP[i]) for i in (0, 1)]
    fa = blended_frame(A)
    zq, xq = 40e-6, fa['xb'] + fa['tau'] * (40e-6 - fa['zb']) + 1.0 * fa['sxi']     # a query point, u = 1 off the ridge
    uq, wq = to_uw(fa, xq, zq)

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw={'width_ratios': [1.15, 0.9, 1, 1]})
    # (a) snapshots and the blended frame
    a = ax[0]
    for fr, col, lab in ((fk[0], BLUE, 'snapshot k (t_k)'), (fk[1], ORANGE, 'snapshot k+1'), (fa, RED, 'blended frame at t_ret')):
        D = lab_density(fr, X, Z)
        a.contour(Z * 1e6, X * 1e6, D / D.max(), levels=[0.135, 0.6], colors=[col], linewidths=[1.2, 2.0])
        a.plot([], [], color=col, lw=2, label=lab)
    zl = z[np.abs(z - fa['zb']) < 2.2 * fa['sz']]
    for uu in (-2, -1, 0, 1, 2):          # lines of constant u of the blended frame
        a.plot(zl * 1e6, (fa['xb'] + fa['tau'] * (zl - fa['zb']) + uu * fa['sxi']) * 1e6, color=RED, lw=0.6, alpha=0.7)
    a.plot([zq * 1e6], [xq * 1e6], 'x', color='k', ms=11, mew=2.5, label="query (x′, z′, t_ret)")
    a.set_xlim(-160, 160)
    a.set_ylim(-330, 330)
    a.set_xlabel('z [µm]')
    a.set_ylabel('x [µm]')
    a.legend(frameon=False, fontsize=10, loc='upper left')
    a.set_title(f'(a) Blend the frame (a = {A:g}): tilt from\nblended moments, widths log-linear', loc='left', fontsize=12, weight='bold')
    # (b) the fixed grid with the stencil
    a = ax[1]
    ug = np.arange(-5, 5.0001, 10 / 60)
    wg = np.arange(-5, 5.0001, 10 / 60)
    UG, WG = np.meshgrid(ug, wg, indexing='ij')
    a.imshow(F(UG, WG).T, origin='lower', extent=[ug[0], ug[-1], wg[0], wg[-1]], cmap='Reds', aspect='auto')
    du = ug[1] - ug[0]
    i0 = int(np.floor((uq - ug[0]) / du)) - 1
    j0 = int(np.floor((wq - wg[0]) / du)) - 1
    for di in range(4):
        for dj in range(4):
            a.plot(ug[i0 + di], wg[j0 + dj], 'o', color='k', ms=4)
    a.plot([uq], [wq], 'x', color='k', ms=11, mew=2.5)
    a.set_xlim(uq - 2.5, uq + 2.5)
    a.set_ylim(wq - 2.5, wq + 2.5)
    a.set_xlabel('u')
    a.set_ylabel('w')
    a.set_title('(b) Read each snapshot\'s fixed grid\nat the same (u, w): 4×4 B-spline taps', loc='left', fontsize=12, weight='bold')
    # (c) lab-field blend vs (d) frame blend
    ghost = (1 - A) * lab_density(fk[0], X, Z) + A * lab_density(fk[1], X, Z)
    good = lab_density(fa, X, Z)
    for a, D, tt in ((ax[2], ghost, '(c) Blending the lab-frame fields:\ntwo ribbons ("ghosting")'),
                     (ax[3], good, '(d) Blending the frame:\none ribbon at the intermediate tilt')):
        a.imshow(D, origin='lower', extent=[z[0] * 1e6, z[-1] * 1e6, x[0] * 1e6, x[-1] * 1e6], cmap='Reds', aspect='auto')
        a.set_xlabel('z [µm]')
        a.set_title(tt, loc='left', fontsize=12, weight='bold')
    ax[2].set_ylabel('x [µm]')
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'interp_frame.png'), dpi=200)
    print('blended tilt', fa['tau'], 'query (u, w)', uq, wq)


if __name__ == '__main__':
    main()
