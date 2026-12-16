"""
Where does 2D CSR differ from 1D, and how much of it does the transverse force cancel? A single dipole, no chirp
(progress_facet_bc20.md 14): 5 GeV, 1 nC, sigma_z 20 um, eps_n ~ 1 um, sigma_E 10 keV, 1M particles; a 0.1 m
drift (+ 20 m synthetic straight history), the dipole (R = 10 m, E1 = E2 = 0), a 1 m drift after it.

  length scan  L / L_f = 0.5, 1, 2, 4, 8, 10 (L_f = (24 R^2 sigma_z)^(1/3) = 0.363 m) at sigma_x = 200 um
  size scan    sigma_x = 50, 500, 1000, 2000 um at L = 2 L_f  (Derbenev's sigma_x / (sigma_z^(2/3) R^(1/3)):
               0.031 ... 1.25; 200 um = 0.13 is in the length scan)
Each case: 2D (the chicane-scan recipe), 2D without the transverse force, 1D (the 2D z smoothing), CSR off.

    CC=$CONDA_PREFIX/bin/gcc python run_dipole_study.py <run> [<run> ...]
    python run_dipole_study.py --list
Output: test/benchmark_results/dipole_study/<run>.npz (run_dfcsr_bc20.main).
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import run_dfcsr_bc20 as RD  # noqa: E402
import run_chicane_scan as CS  # noqa: E402

OUT = os.path.join(HERE, '..', 'benchmark_results', 'dipole_study')
R0, SZ = 10.0, 20e-6
LF = (24 * R0 ** 2 * SZ) ** (1 / 3)
EPS_GEO = 0.102e-9                                  # m (eps_n ~ 1 um at 5 GeV)
CASES = {}
for _k in (0.5, 1, 2, 4, 8, 10):
    CASES[f'L{_k:g}'] = dict(L=_k * LF, sx=200e-6)
for _sx in (50, 500, 1000, 2000):
    CASES[f'sx{_sx}'] = dict(L=2 * LF, sx=_sx * 1e-6)

RUNS = {}
for _c in CASES:
    RUNS[f'dp_2d_{_c}'] = dict(cls='2d', case=_c)
    RUNS[f'dp_2dnoT_{_c}'] = dict(cls='2d', case=_c, mesh=dict(transverse_on=0))
    RUNS[f'dp_1d_{_c}'] = dict(cls='1d', case=_c)
    RUNS[f'dp_off_{_c}'] = dict(cls='1d', case=_c, mesh=dict(compute_CSR=0, apply_CSR=0, write_wakes=False))


def config(name):
    r = RUNS[name]
    c = CASES[r['case']]
    os.makedirs(os.path.join(OUT, 'inputs'), exist_ok=True)
    beam = {'n_particle': 1000000, 'species': 'electron', 'random': {'type': 'hammersley'},
            'start': {'type': 'time', 'tstart': {'value': 0, 'units': 'sec'}},
            'total_charge': {'value': 1, 'units': 'nC'},
            'x_dist': {'type': 'gaussian', 'sigma_x': {'value': 1.0, 'units': 'um'}},
            'y_dist': {'type': 'gaussian', 'sigma_y': {'value': 63.937, 'units': 'um'}},
            'z_dist': {'type': 'gaussian', 'avg_z': {'value': 0, 'units': 'mm'}, 'sigma_z': {'value': SZ * 1e6, 'units': 'um'}},
            'px_dist': {'type': 'gaussian', 'sigma_px': {'value': 22.2636, 'units': 'keV/c'}},
            'py_dist': {'type': 'gaussian', 'sigma_py': {'value': 22.2636, 'units': 'keV/c'}},
            'pz_dist': {'type': 'gaussian', 'avg_pz': {'value': 5, 'units': 'GeV/c'}, 'sigma_pz': {'value': 10, 'units': 'keV/c'}},
            'transforms': {
                'twiss_x': {'type': 'set_twiss x', 'beta': {'value': c['sx'] ** 2 / EPS_GEO, 'units': 'meter'},
                            'alpha': {'value': 0.0, 'units': 'dimensionless'},
                            'emittance': {'value': EPS_GEO * 1e9, 'units': 'nanometer'}},
                'twiss_y': {'type': 'set_twiss y', 'beta': {'value': 13.0, 'units': 'meter'},
                            'alpha': {'value': 0.0, 'units': 'dimensionless'},
                            'emittance': {'value': EPS_GEO * 1e9, 'units': 'nanometer'}}}}
    bf = os.path.join(OUT, 'inputs', f'beam_{r["case"]}.yaml')
    yaml.safe_dump(beam, open(bf, 'w'))
    lat = {'step_size': 0.05,
           'D0': {'type': 'drift', 'L': 0.1, 'nsep': 1},
           'B': {'type': 'dipole', 'L': float(c['L']), 'angle': float(c['L'] / R0), 'E1': 0.0, 'E2': 0.0, 'nsep': 1},
           'Dx': {'type': 'drift', 'L': 1.0, 'nsep': 1}}
    lf = os.path.join(OUT, 'inputs', f'lattice_{r["case"]}.yaml')
    yaml.safe_dump(lat, open(lf, 'w'), sort_keys=False)
    cfg = dict(input_beam=dict(style='distgen', distgen_input_file=bf), input_lattice=dict(lattice_input_file=lf),
               step_control=dict(CS.SC), particle_deposition=dict(CS.DEP), CSR_integration=dict(CS.INTEG),
               CSR_computation=dict(CS.MESH, workdir=OUT, write_name=name, **r.get('mesh', {})))
    if r['cls'] == '2d':
        cfg['CSR_computation'].update(CS.GPU)
    else:
        cfg['CSR_1D'] = dict(CS.D1, nbins=300, nsmooth=2)
    f = os.path.join(OUT, 'inputs', f'{name}.yaml')
    yaml.safe_dump(cfg, open(f, 'w'), sort_keys=False)
    return f


if __name__ == '__main__':
    if '--list' in sys.argv:
        for c, v in CASES.items():
            print(f'{c:7s} L = {v["L"]:.3f} m ({v["L"] / LF:.1f} L_f, angle {v["L"] / R0 * 180 / 3.14159:.1f} deg), '
                  f'sigma_x = {v["sx"] * 1e6:.0f} um, Derbenev {v["sx"] / (SZ ** (2 / 3) * R0 ** (1 / 3)):.3f}')
        sys.exit()
    RD.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    RD.RUNS.update(RUNS)
    RD.config = config
    for name in sys.argv[1:]:
        RD.main(name)
