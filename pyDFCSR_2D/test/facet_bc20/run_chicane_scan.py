"""
Chirp scan of the 4-dipole benchmark chicane (chicane_2d_vs_1d.py: 5 GeV, 1 nC, sigma_z 200 um, 1e6 particles),
the BC20 scan's study done the same way (progress_facet_bc20.md 13, progress.md): 2D with the BC20-converged recipe
adapted to the chicane, 2D without the transverse force, 1D with the 2D recipe's z smoothing, CSR off; spot
checks of the recipe at f = 1.10. The chirp factor f scales the distgen z:pz shear: -180 f GeV/c/m (h0 = -36 1/m).

    CC=$CONDA_PREFIX/bin/gcc python run_chicane_scan.py <run> [<run> ...]
    python run_chicane_scan.py --list

Output: test/benchmark_results/chicane_scan/<run>.npz (run_dfcsr_bc20.main: element-exit moments, coords_end).
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import run_dfcsr_bc20 as RD  # noqa: E402

INP = os.path.join(HERE, '..', '..', 'example', 'input')
OUT = os.path.join(HERE, '..', 'benchmark_results', 'chicane_scan')
GPU = dict(backend='torch', device='cuda', torch_compile=True, torch_bands=True, torch_deposit=True)
F = (0.80, 0.90, 1.00, 1.05, 1.08, 1.10, 1.12, 1.15)

DEP = dict(method='bspline_comoving', xbins=100, zbins=1200, xlim=5, zlim=5, smoothing_sigma=1.0, poly_degree=1,
           velocity_threshold=1000, vx_model='affine', curvature=True, curv_zlim=4.0, frame='quantile',
           frame_quantile=0.005, frame_margin=0.1, smoothing_sigma_z=26.0, smoothing_res_fwhm=0.05)
INTEG = dict(n_formation_length=1, xbins=100, zbins=200, drift_cutoff=0.0, tangent_bands=True, drift_reach=True,
             drift_snap_thin=0.01, far_fine_max=500, band_jacobian_min=0.2, prev_bend_reach=True, prev_bend_grade=0.02,
             near_cell=0.25, near_adapt=True, near_adapt_x=True, far_adapt_x=True, prehistory=20.0)
MESH = dict(compute_CSR=1, apply_CSR=1, transverse_on=1, mesh_mode='charge', xbins=40, zbins=160, xlim=4, zlim=4,
            mesh_x_quantile=0.01, mesh_z_quantile=0.001, write_beam=None, write_wakes=True)
SC = dict(mode='auto', kick_interval='midpoint', n_sub=400, kick_placement='csr1d', kick_tol=0.005, kick_h_max=0.5,
          kick_prepass_particles=20000, kick_kappa_refine=4, kick_h_exit=0.05)
D1 = dict(bin_mode='peak', bins_per_fwhm=20, smooth_frac=26 / 1200, smooth_res_fwhm=0.05, drift_cutoff=0.0)

RUNS = {}
for _f in F:
    RUNS[f'ch_2d_f{_f:.3f}'] = dict(cls='2d', f=_f)
    RUNS[f'ch_2dnoT_f{_f:.3f}'] = dict(cls='2d', f=_f, mesh=dict(transverse_on=0))
    RUNS[f'ch_1d_f{_f:.3f}'] = dict(cls='1d', f=_f)
    RUNS[f'ch_off_f{_f:.3f}'] = dict(cls='1d', f=_f, mesh=dict(compute_CSR=0, apply_CSR=0, write_wakes=False))
# the final chicane scan: x window +-11 sigma (+-5 was 2-4% off, +-7 / 9 / 11 agree to 0.3% at f = 1.10, 1% at
# f = 1.00), 220 x' nodes (scaled with the window)
for _f in F:
    RUNS[f'ch11_2d_f{_f:.3f}'] = dict(cls='2d', f=_f, dep=dict(xlim=11, xbins=220), integ=dict(xbins=220))
    RUNS[f'ch11_2dnoT_f{_f:.3f}'] = dict(cls='2d', f=_f, dep=dict(xlim=11, xbins=220), integ=dict(xbins=220),
                                          mesh=dict(transverse_on=0))
# recipe spot checks at f = 1.10 (near maximum compression)
RUNS['ch_2d_f1.100_z2400'] = dict(cls='2d', f=1.10, dep=dict(zbins=2400, smoothing_sigma_z=52.0))
RUNS['ch_2d_f1.100_xp200'] = dict(cls='2d', f=1.10, integ=dict(xbins=200))
RUNS['ch_2d_f1.100_xlim7'] = dict(cls='2d', f=1.10, dep=dict(xlim=7, xbins=140), integ=dict(xbins=140))
RUNS['ch_2d_f1.100_hexit'] = dict(cls='2d', f=1.10, sc=dict(kick_h_exit=0.025))
# the x window (+-7 sigma moved f = 1.10 by 3.8%): +-9 and +-11 sigma at the same x cell, x' nodes scaled with the
# window (the x' band width is proportional to it), at f = 1.10 and 1.00
for _f, _x in ((1.10, 9), (1.10, 11), (1.00, 7), (1.00, 11)):
    RUNS[f'ch_2d_f{_f:.3f}_xlim{_x}'] = dict(cls='2d', f=_f, dep=dict(xlim=_x, xbins=20 * _x), integ=dict(xbins=20 * _x))


def config(name):
    r = RUNS[name]
    os.makedirs(os.path.join(OUT, 'inputs'), exist_ok=True)
    b = yaml.safe_load(open(os.path.join(INP, 'chicane_init_beam.yaml')))
    b['transforms']['s1']['shear_coefficient']['value'] = -180.0 * r['f']
    bf = os.path.join(OUT, 'inputs', f'beam_f{r["f"]:.3f}.yaml')
    yaml.safe_dump(b, open(bf, 'w'))
    cfg = dict(input_beam=dict(style='distgen', distgen_input_file=bf),
               input_lattice=dict(lattice_input_file=os.path.join(INP, 'chicane_lattice.yaml')),
               step_control=dict(SC, **r.get('sc', {})),
               particle_deposition=dict(DEP, **r.get('dep', {})),
               CSR_integration=dict(INTEG, **r.get('integ', {})),
               CSR_computation=dict(MESH, workdir=OUT, write_name=name, **r.get('mesh', {})))
    if r['cls'] == '2d':
        cfg['CSR_computation'].update(GPU)
    else:
        cfg['CSR_1D'] = dict(D1, nbins=300, nsmooth=2)
    f = os.path.join(OUT, 'inputs', f'{name}.yaml')
    yaml.safe_dump(cfg, open(f, 'w'), sort_keys=False)
    return f


if __name__ == '__main__':
    if '--list' in sys.argv:
        print('\n'.join(RUNS))
        sys.exit()
    RD.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    RD.RUNS.update(RUNS)
    RD.config = config
    for name in sys.argv[1:]:
        RD.main(name)
