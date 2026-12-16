"""
Formula images for the Talman / Stupakov slides (make_bc20_slides.py): matplotlib mathtext, transparent PNGs in
benchmark_results/slides_bc20/. Gaussian units as in the sources (Lee 1990 Eq. 42; Derbenev & Shiltsev 1996 Eq. 48;
Stupakov, PRAB 25, 014401 (2022) Eqs. 41, 42, 44, and the renormalized force of his Sec. II).
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'benchmark_results', 'slides_bc20')
os.makedirs(OUT, exist_ok=True)

FORMULAS = {
    'talman_line': r'$F_{\mathrm{T}} = -(E_r + B_z) = \frac{2\lambda}{R}\,\left[1 + \ln\frac{8R}{x} + \ldots\right]$',
    'talman_bunch': r'$F_{\mathrm{T}} = \frac{e A_s}{R},\quad A_s \approx N e\,\lambda(s)\,'
                    r'\ln\frac{(R\sigma_s^2)^{2/3}}{\sigma_\perp^2}$',
    'stupakov42': r'$\frac{F_\perp}{e} = \lambda(u)\,\kappa\left[2\ln\frac{\sigma_z^{2/3}}{\kappa^{1/3}\sigma_\perp}'
                  r' + 2\ln 2 - 2 + \frac{1}{3}\ln 3 + G(x,y)\right]'
                  r' + \kappa\int_0^\infty \ln\frac{\zeta}{\sigma_z}\left[\frac{1}{3}\lambda^\prime(u-\zeta)'
                  r' - \lambda^\prime(u+\zeta)\right] d\zeta$',
    'stupakovG': r'$G(x) = -\frac{1}{\sqrt{2\pi}\,\sigma_x}\int dx^\prime\, e^{-x^{\prime 2}/2\sigma_x^2}\,'
                 r'\ln\frac{(x-x^\prime)^2}{\sigma_x^2}\qquad\mathrm{(flat\ beam,\ Eq.\ 44)}$',
    'eom': r'$\frac{d^2x}{ds^2} = -\kappa^2 x + \kappa\,\frac{\Delta H - e\phi}{\gamma m c^2}'
           r' + \frac{e\,(E_x - B_y)}{\gamma m c^2},\qquad H = \gamma m c^2 + e\phi$',
    'renorm': r'$\mathcal{F} = e\,(-\kappa\phi + E_x - B_y)\ \ \longrightarrow\ \ -2e\kappa\lambda'
              r'\qquad\mathrm{(steady\ state:\ the\ logarithm\ cancels)}$',
    'lee': r'$\delta\gamma = -\frac{e}{m c^2}\,E_r\,\delta r$',
}


def render(name, tex, size=20):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size, color='#222222')
    fn = os.path.join(OUT, f'{name}.png')
    fig.savefig(fn, dpi=220, transparent=True, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    return fn


if __name__ == '__main__':
    for k, v in FORMULAS.items():
        print(render(k, v))
