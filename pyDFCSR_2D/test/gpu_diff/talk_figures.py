"""
Extra figures for the algorithm talk (make_talk_slides.py). Numbers are from the logs:
progress_gpu.md 12, 19, 22 and DFCSR_2D_methods.md. Writes benchmark_results/slides/talk_*.png.
"""
import os

import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'benchmark_results', 'slides')
B, O, A = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#222', '#666', '#e6e6e6'
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999', 'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.titlesize': 14, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'mathtext.fontset': 'cm'})


def eq_retarded():
    fig = plt.figure(figsize=(7.2, 3.6))
    L = [(0.96, r'$W(\mathbf{r},t)=W_1+W_2,\qquad t_{\rm ret}=t-|\mathbf{r}-\mathbf{r}^\prime|/c$', 17),
         (0.70, r'$W_1=-c\!\int\!\frac{d^2r^\prime}{|\mathbf{r}^\prime-\mathbf{r}|}\,'
                r'[\boldsymbol{\beta}-(\boldsymbol{\beta}\cdot\boldsymbol{\beta}^\prime)\boldsymbol{\beta}^\prime]\cdot'
                r'\nabla^\prime\rho(\mathbf{r}^\prime,t_{\rm ret})$', 17),
         (0.42, r'$W_2=c\!\int\!\frac{d^2r^\prime}{|\mathbf{r}^\prime-\mathbf{r}|}\,'
                r'(\boldsymbol{\beta}\cdot\boldsymbol{\beta}^\prime)\,\rho^\prime\,\nabla^\prime\!\cdot\boldsymbol{\beta}^\prime$', 17),
         (0.15, r'(and the transverse force $F_\perp$: same sources, $|\mathbf{r}-\mathbf{r}^\prime|^{-2,-3}$ kernels)', 13)]
    for y, t, s in L:
        fig.text(0.01, y, t, fontsize=s, va='top', color=INK)
    fig.savefig(os.path.join(OUT, 'talk_eq_retarded.png'), dpi=220, transparent=True, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def gpu_times():
    fig, a = plt.subplots(figsize=(8.6, 3.6))
    rows = [('Mac (Apple Silicon), numba, 6 MPI ranks', 156, True),
            ('RTX 5000 Ada workstation GPU, 28 Nov', 44.2, True),
            ('RTX 5000 Ada, layout work moved to GPU, 1 Dec', 26.3, True),
            ('1 × H100 (estimate)', 7, False)]
    y = list(range(len(rows)))[::-1]
    for yi, (lab, v, meas) in zip(y, rows):
        a.barh(yi, v, color=B if meas else '#a9c9f0', height=0.55, hatch=None if meas else '//',
               edgecolor='white' if meas else B, lw=0)
        a.text(v + 2, yi, (f'{v:.0f} min' if v > 10 else '6–8 min') + ('' if meas else '  (estimate)'), va='center')
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in rows], fontsize=12)
    a.set_xlim(0, 195)
    a.set_xlabel('wall time [min]')
    a.set_title('BC20, 1e6 particles: same result')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'talk_gpu_times.png'), dpi=200)
    plt.close(fig)


def theta_scan():
    # progress_gpu.md 19: coarse 20k chicane at chirp f = 0.25
    d = [-2, -1, -0.5, 0, 0.5, 1, 2]
    e2 = [-215.16, -221.19, -218.40, -217.16, -217.34, -225.70, -230.27]
    e1d = {-2: -216.643, 0: -222.340, 2: -228.140}
    th0 = 0.0483
    g_ad = 1.78319e4                                   # keV/rad, frozen structure
    fig, a = plt.subplots(figsize=(8.6, 5.4))
    a.plot(d, e2, 'o-', color=B, lw=2, ms=8, mec='white', mew=2, label='2D coarse, each run its own structure')
    xs = [-0.6, 0.6]
    a.plot(xs, [e2[3] + g_ad * th0 * x / 100 for x in xs], color=O, lw=2.5,
           label='2D coarse, autodiff at θ₀')
    a.plot(list(e1d), list(e1d.values()), 's--', color=A, ms=7, label='1D model')
    # progress_gpu.md 23: the same with finer integration (200 x' nodes, 400 s' columns)
    df_ = [-0.5, 0, 0.5, 1]
    ef_ = [-222.1177, -223.9899, -225.6714, -227.2236]
    a.plot(df_, ef_, 'o-', color='#A4001D', lw=2, ms=7, mec='white', mew=1.5, label='2D, finer integration')
    a.plot(xs, [ef_[1] - 8.71947e3 * th0 * x / 100 for x in xs], color='#A4001D', lw=1.5, ls=':',
           label='2D autodiff, finer integration')
    a.set_xlabel('change of the bend angle θ [%]')
    a.set_ylabel('⟨ΔE⟩ [keV]')
    a.grid(color=GRID)
    a.legend(fontsize=10.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
    a.set_title('Chicane at f = 0.25: coarse vs resolved quadrature')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'talk_theta_scan.png'), dpi=200)
    plt.close(fig)


def eq_causal():
    fig = plt.figure(figsize=(6.4, 1.9))
    L = [(0.97, r'$z^\prime = s^\prime - c\,t_{\rm ret} = z - \Delta(s^\prime),\qquad'
                r'\Delta(s^\prime) = (s - s^\prime) - |\mathbf{r}(s) - \mathbf{r}(s^\prime)|$', 15),
         (0.62, r'causal edge $s^\prime_c$:$\quad\Delta(s^\prime_c) = z - z_{\rm tail}$', 15),
         (0.33, r'small angles: $\Delta \approx \frac{\ell^3}{24R^2}\,\frac{\ell + 4d}{\ell + d}$'
                r'$\quad$ ($\ell$ before the exit, $d$ after it)', 15)]
    for y, t, sz in L:
        fig.text(0.01, y, t, fontsize=sz, va='top', color=INK)
    fig.savefig(os.path.join(OUT, 'talk_eq_causal.png'), dpi=220, transparent=True, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def eq_interp():
    fig = plt.figure(figsize=(6.6, 2.1))
    L = [(0.98, r'$a=\frac{t_{\rm ret}-t_k}{t_{k+1}-t_k},\quad w=\frac{z^\prime-\bar z_a}{\sigma_{z,a}},\quad'
                r'u=\frac{x^\prime-\bar x_a(z^\prime)}{\sigma_{\xi,a}}-g_a(w)$', 15),
         (0.66, r'$\hat F=(1-a)\,F_k(u,w)+a\,F_{k+1}(u,w),\qquad\rho(x^\prime,z^\prime,t_{\rm ret})=\frac{\hat F}{\sigma_{\xi,a}\,\sigma_{z,a}}$', 15),
         (0.33, r'$\partial_{x^\prime}\rho=\frac{\partial_u\hat F}{\sigma_\xi\,J},\quad'
                r'\partial_{z^\prime}\rho=\frac{1}{J}\left[\frac{\partial_w\hat F}{\sigma_z}-'
                r'\left(\frac{\tau_a}{\sigma_\xi}+\frac{g_a^\prime}{\sigma_z}\right)\partial_u\hat F\right],\quad J=\sigma_\xi\sigma_z$', 14)]
    for y, t, sz in L:
        fig.text(0.01, y, t, fontsize=sz, va='top', color=INK)
    fig.savefig(os.path.join(OUT, 'talk_eq_interp.png'), dpi=220, transparent=True, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def eq_retarded_condition():
    fig = plt.figure(figsize=(5.2, 2.6))
    L = [(0.99, r'source on the beam axis at the retarded time:', 12),
         (0.88, r'$x^\prime=\tau\,z^\prime+b,\quad z^\prime=s^\prime-ct_{\rm ret},\quad'
                r'ct_{\rm ret}=ct-|\mathbf{q}-x^\prime\mathbf{n}(s^\prime)|$', 13),
         (0.70, r'$\mathbf{q}=\mathbf{r}_0(s)-\mathbf{r}_0(s^\prime)+x\,\mathbf{n}(s)$', 13),
         (0.53, r'$\Rightarrow\ \frac{x^\prime-b}{\tau}+T=|\mathbf{q}-x^\prime\mathbf{n}^\prime|>0,'
                r'\quad T=ct-s^\prime$', 13),
         (0.30, r'$x^\prime_\pm=\frac{\tau\left[T_b+n_q\tau\pm\sqrt{(\tau^2-1)(T_b^2-q^2)+(n_q\tau+T_b)^2}\right]}'
                r'{\tau^2-1}$', 13),
         (0.08, r'$T_b=T-b/\tau,\ n_q=\mathbf{n}^\prime\cdot\mathbf{q}$;  $\tau, b$ at $t_{\rm ret}(x^\prime)$: fixed point', 12)]
    for y, t, sz in L:
        fig.text(0.01, y, t, fontsize=sz, va='top', color=INK)
    fig.savefig(os.path.join(OUT, 'talk_eq_retcond.png'), dpi=220, transparent=True, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def chicane_1d2d():
    # talman_cancellation.md 7.1: runs 2dR, 2dR_noT, 1d_full (benchmark chicane, same tracking and schedule)
    els = ['B1', 'D1', 'B2', 'D2', 'B3', 'D3', 'B4', 'Df']
    e2 = [-0.9, -49, -108, -41, -624, -1468, -231, -150]
    e2n = [-0.9, -49, -109, -42, -626, -1459, -242, -154]
    e1 = [-3.0, -66, -8.5, -70, -139, -933, -366, -161]
    ORANGE = '#E17000'
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={'width_ratios': [2.3, 1, 1]})
    a = ax[0]
    xs = np.arange(len(els))
    wdt = 0.27
    a.bar(xs - wdt, e2, wdt * 0.92, color=B, label='2D')
    a.bar(xs, e2n, wdt * 0.92, color=ORANGE, label='2D, transverse force off')
    a.bar(xs + wdt, e1, wdt * 0.92, color=A, label='1D')
    a.set_xticks(xs)
    a.set_xticklabels(els)
    a.axhline(0, color='#999', lw=0.8)
    a.set_ylabel('energy change per element [keV]')
    a.legend(fontsize=11, loc='lower left')
    a.set_title('Energy loss: 2D −2672, no-T −2682, 1D −1746 keV', fontsize=13)
    a.grid(axis='y', color=GRID)
    for a, vals, lab, tt in ((ax[1], [28.8, 157.8, 10.4], 'core slice σ_E change [keV]', 'Slice energy spread'),
                             (ax[2], [0.490, 0.952, 0.549], 'emittance growth [µm] (η-corrected)', 'Emittance growth')):
        bars = a.bar([0, 1, 2], vals, 0.65, color=[B, ORANGE, A])
        for xb, v in zip([0, 1, 2], vals):
            a.text(xb, v * 1.02, f'{v:g}', ha='center', va='bottom', fontsize=12)
        a.set_xticks([0, 1, 2])
        a.set_xticklabels(['2D', '2D no-T', '1D'])
        a.set_ylabel(lab)
        a.set_ylim(0, max(vals) * 1.18)
        a.set_title(tt, fontsize=13)
        a.grid(axis='y', color=GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'talk_chicane_1d2d.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    eq_retarded()
    gpu_times()
    theta_scan()
    eq_causal()
    eq_interp()
    eq_retarded_condition()
    chicane_1d2d()
    print('written to', os.path.abspath(OUT))
