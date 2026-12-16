"""
Transport pyDFCSR's ENDBC20 beams through the rest of Sergei's lattice with Tao (no collective effects), to
predict what the FACET-II diagnostics would read (progress_facet_bc20.md 13).

    conda run -n bmad-wch python tao_transport.py <run> [<run> ...] [--n 200000]

<run>: a pyDFCSR run in runs_gpu/ or runs/ with coords_end (bmad-x x px y py z pz at ENDBC20, P0C = the
lattice's). The beam is converted to openPMD (t = -z / (beta c), so Bmad's z = -beta c (t - t_ref) gives back
the same z; checked against the input at ENDBC20) and tracked ENDBC20 -> END. Writes
runs_gpu/transport_<run>.npz: at each diagnostic the centroid (x, y), rms sizes, the beam (x px y py z pz) of a
fixed subsample, and the full-beam projected emittances.
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from pytao import Tao

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'example', 'bmad_Wchicane_Sergei', 'S2E_reference', 'E320_17418_2026-10-19')
RES = os.path.join(HERE, '..', 'benchmark_results', 'facet_bc20')
DIRS = (os.path.join(RES, 'runs_gpu'), os.path.join(RES, 'runs'))
DIAG = ('ENDBC20', 'M1FF', 'M4FF', 'M5FF', 'USOTR', 'IPOTR1', 'IPWS1', 'IPOTR2', 'IPWS3', 'DSOTR', 'M1EX', 'M3EX',
        'DTOTR', 'CNEAR', 'PDUMP')
C0 = 299792458.0
ME = 0.51099895e6
Q = 1.6e-9


def load(name):
    for d in DIRS:
        f = os.path.join(d, name + '.npz')
        if os.path.exists(f):
            z = np.load(f)
            return np.array(z['coords_end']), float(z['p0c'])
    raise FileNotFoundError(name)


def to_pmd(c, p0c, fname):
    from pmd_beamphysics import ParticleGroup
    x, px, y, py, z, pz = c
    p = p0c * (1.0 + pz)
    gam = np.sqrt(p ** 2 + ME ** 2) / ME
    beta = np.sqrt(1.0 - 1.0 / gam ** 2)
    n = x.size
    data = dict(x=x, px=px * p0c, y=y, py=py * p0c, z=np.zeros(n),
                pz=np.sqrt(np.maximum(p ** 2 - (px * p0c) ** 2 - (py * p0c) ** 2, 0.0)),
                t=-z / (beta * C0), status=np.ones(n, dtype=int), weight=np.full(n, Q / n), species='electron')
    ParticleGroup(data=data).write(fname)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    nsub = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 0
    if nsub:
        args.remove(str(nsub))
    for run in args:
        c, p0c = load(run)
        if nsub:
            c = c[:, np.sort(np.random.default_rng(0).choice(c.shape[1], nsub, replace=False))]
        tmp = tempfile.mkdtemp(prefix='tr_')
        shutil.copy(os.path.join(SRC, 'lattice.bmad'), tmp)
        to_pmd(c, p0c, os.path.join(tmp, 'beam.h5'))
        tao = Tao(f"-lat {tmp}/lattice.bmad -noplot -noinit")
        assert abs(tao.ele_gen_attribs('ENDBC20')['P0C'] - p0c) < 1e-3 * p0c, 'P0C mismatch'
        for cmd in ("set bmad_com radiation_fluctuations_on = F", "set bmad_com radiation_damping_on = F",
                    "set bmad_com csr_and_space_charge_on = F", "set bmad_com sr_wakes_on = F",
                    "set bmad_com lr_wakes_on = F", "set bmad_com aperture_limit_on = F",
                    f"set beam_init position_file = {tmp}/beam.h5", "set beam track_start = ENDBC20",
                    "set beam track_end = END", "set beam saved_at = " + ', '.join(DIAG),
                    "set global track_type = beam"):
            tao.cmd(cmd)
        out = dict(names=np.array(DIAG), p0c=p0c)
        sub = np.random.default_rng(1).choice(c.shape[1], min(100000, c.shape[1]), replace=False)
        for nm in DIAG:
            cc = np.array([tao.bunch1(nm, k) for k in ('x', 'px', 'y', 'py', 'z', 'pz', 'state')])
            alive = cc[6] == 1
            out[f'{nm}_mean'] = cc[:6, alive].mean(1)
            out[f'{nm}_std'] = cc[:6, alive].std(1)
            out[f'{nm}_sub'] = cc[:6, sub]
            out[f'{nm}_alive'] = alive.mean()
            g = (1 + cc[5, alive].mean()) * tao.ele_gen_attribs(nm)['P0C'] / ME
            out[f'{nm}_emit_x'] = np.sqrt(np.linalg.det(np.cov(cc[0, alive], cc[1, alive]))) * g
            out[f'{nm}_emit_y'] = np.sqrt(np.linalg.det(np.cov(cc[2, alive], cc[3, alive]))) * g
        z_in = np.array(tao.bunch1('ENDBC20', 'z'))
        out['check_z'] = np.abs(z_in - c[4]).max()
        out['check_pz'] = np.abs(np.array(tao.bunch1('ENDBC20', 'pz')) - c[5]).max()
        tag = f'_{nsub}' if nsub else ''
        np.savez(os.path.join(RES, 'runs_gpu', f'transport_{run}{tag}.npz'), **out)
        print(f'{run}: max |z - z_in| at ENDBC20 {out["check_z"]:.2e} m, max |pz - pz_in| {out["check_pz"]:.2e}; '
              + ', '.join(f'{nm} <x> {out[nm + "_mean"][0] * 1e6:+.1f} um' for nm in ('M4FF', 'M5FF', 'M1EX', 'M3EX')))
        shutil.rmtree(tmp)


if __name__ == '__main__':
    main()
