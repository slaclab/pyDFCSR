"""
The chirp scan of BC20 on Sergei's beam: one definition of the chirp change for every code.

A beam at chirp factor f has, in Bmad coordinates (pz = p/P0C - 1, z = -beta c (t - t_ref)),

    pz_i -> pz_i + (f - 1) * H0 * (z_i - <z>),

with H0 = d<pz>/dz of the linear fit to Sergei's 20k BEGBC20 beam (78.04 1/m): f = 1 is the beam as
it is, f = 1.05 has 5% more linear chirp; everything else (the nonlinear chirp, the slice energy
spread, the transverse phase space) is kept.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B20K = os.path.join(HERE, '..', '..', 'example', 'input', 'facet_bc20_beam.txt')


def h0():
    b = np.loadtxt(B20K)
    return float(np.polyfit(b[:, 4], b[:, 5], 1)[0])


def apply(z, pz, f, H0=None):
    """pz of the beam at chirp factor f (Bmad z, pz)."""
    H0 = h0() if H0 is None else H0
    return pz + (f - 1.0) * H0 * (z - z.mean())


def pyfile(f, n=1_000_000, out_dir=None):
    """The bmad-x text beam (x px y py z pz) of the n-particle upsampled beam at chirp factor f."""
    src = os.path.join(HERE, '..', '..', 'example', 'input', f'facet_bc20_beam_{n}.txt')
    out_dir = out_dir or os.path.dirname(src)
    dst = os.path.join(out_dir, f'facet_bc20_beam_{n}_chirp{f:.3f}.txt')
    if not os.path.exists(dst):
        b = np.loadtxt(src)
        b[:, 5] = apply(b[:, 4], b[:, 5], f)
        np.savetxt(dst, b)
    return dst


if __name__ == '__main__':
    print(f'H0 = {h0():.4f} 1/m')
