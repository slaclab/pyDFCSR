"""
BC20 on Sergei's beam (E320_17418, BEGBC20 -> ENDBC20, 1M upsampled from 20k) on the GPU with the current
algorithm, and a one-knob-at-a-time convergence ladder modelled on Indranil's FACET "na2" study
(reference/collaborator_file/proposed_setup_summary.pdf) and his LCLS BC2 report (LCLS_CSR_convergence_report.pdf).

    CC=$CONDA_PREFIX/bin/gcc python run_sergei_gpu.py <run> [<run> ...]
    python run_sergei_gpu.py --list

Nominal 'na2' = Indranil's proposed FACET setup:
  deposition  quantile frame, 400 x 1200 over +-5 sigma, smoothing 8 / 26 bins (z capped at 0.1 FWHM),
              curv_zlim 4, frame_margin 0.1
  wake mesh   charge mesh 40 x 160, x rows on the 0.2% quantiles, z axis on the 0.1% quantiles
  integration n_fl 1, far_zbins 200, x' 100 + error-based refinement everywhere (tol 1e-3), near_adapt,
              near_grade 0.025, drift_causal_grade 0.00125, prev_bend_grade 0.00125, prehistory 45 m
              (the lattice starts at B1LE), reach_straight 40, drift_causal_reach, seam_ratio 2
  kicks       csr1d placement, kick_tol 0.005, h_max 0.5, 20k pre-pass, kappa_refine 4, h_exit 0.1
  GPU         torch backend, CUDA, compiled, bands and deposit on the GPU
Each variant changes one knob (or one consistent group, e.g. grid + smoothing in bins). Output:
test/benchmark_results/facet_bc20/runs_gpu/<run>.npz (+ statistics/wakes h5), via run_dfcsr_bc20.main.
"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_dfcsr_bc20 as RD  # noqa: E402

GPU = dict(backend='torch', device='cuda', torch_compile=True, torch_bands=True, torch_deposit=True)
B1M = 'input/facet_bc20_beam_1000000.txt'

DEP = dict(RD.PIN_2D_DEP, frame='quantile', frame_quantile=0.005, frame_margin=0.1, xbins=400, zbins=1200,
           smoothing_sigma=8.0, smoothing_sigma_z=26.0, smoothing_res_fwhm=0.1)
MESH = dict(mesh_mode='charge', xbins=40, zbins=160, xlim=4, zlim=4, mesh_x_quantile=0.002, mesh_z_quantile=0.001)
INTEG = dict(near_adapt=True, near_adapt_x=True, far_adapt_x=True, far_zbins=200, x_adapt_tol=1e-3,
             near_grade=0.025, drift_causal_grade=0.00125, prev_bend_grade=0.00125, prehistory=45.0,
             reach_straight=40.0, drift_causal_reach=True, seam_ratio=2.0)
SC = dict(RD.KP_REF)


def entry(dep=None, mesh=None, integ=None, sc=None, **kw):
    return dict(cls='2d', transverse=1, beam=B1M, dep=dict(DEP, **(dep or {})), csr=dict(MESH, **(mesh or {})),
                integ=dict(INTEG, **(integ or {})), sc=dict(SC, **(sc or {})), **kw)


# our own study (2026-12-14): stage 1 = the November reference recipe (progress_facet_bc20.md 9n: peak frame,
# 100 x 300, z smoothing 6.5 bins capped at 0.1 FWHM, charge mesh 12 x 40) on the current code, with and
# without the 45 m prehistory
PK = dict(RD.RUNS['dfcsr_2d_peak_1M_ref'])
OWN = {
    'pk_ref': (dict(PK, integ=dict(PK['integ'], prehistory=45.0)), 'Nov reference recipe, current code, prehistory 45 m'),
    'pk_ref_pre0': (dict(PK), 'Nov reference recipe, current code, no prehistory'),
}
# stage 2: the quantile frame (whole bunch as source) at 300 / 600 / 1200 / 2400 z bins, everything else as
# pk_ref (x 100 bins, 12 x 40 mesh, the same kicks, prehistory 45 m); the z smoothing scaled with the bins
# (6.5 per 300) so its physical width is the same, and capped at 0.1 FWHM of the peak near the spike
PKQ = dict(OWN['pk_ref'][0])
for _nz in (300, 600, 1200, 2400):
    OWN[f'q{_nz}'] = (dict(PKQ, dep=dict(PKQ['dep'], frame='quantile', zbins=_nz, smoothing_sigma_z=6.5 * _nz / 300)),
                      f'pk_ref with the quantile frame, {_nz} z bins')
# stage 3 (progress_facet_bc20.md 12): from q1200, deposition in x and the wake mesh, one knob per run
Q12 = OWN['q1200'][0]


def _q12(dep=None, csr=None, integ=None, sc=None):
    return dict(Q12, dep=dict(Q12['dep'], **(dep or {})), csr=dict(Q12['csr'], **(csr or {})),
                integ=dict(Q12['integ'], **(integ or {})), sc=dict(Q12['sc'], **(sc or {})))


OWN.update({
    'q1200_x200': (_q12(dep=dict(xbins=200, smoothing_sigma=4.0)), 'x bins 100 -> 200, same physical smoothing'),
    'q1200_x400': (_q12(dep=dict(xbins=400, smoothing_sigma=8.0)), 'x bins 100 -> 400, same physical smoothing'),
    'q1200_sx1': (_q12(dep=dict(smoothing_sigma=1.0)), 'x smoothing halved (2 -> 1 bin of 100)'),
    'q1200_cap05': (_q12(dep=dict(smoothing_res_fwhm=0.05)), 'z smoothing cap 0.1 -> 0.05 FWHM'),
    'q1200_xlim7': (_q12(dep=dict(xlim=7, xbins=140)), 'x window 5 -> 7 sigma, same x cell'),
    'q1200_m12x80': (_q12(csr=dict(zbins=80)), 'wake mesh 12 x 40 -> 12 x 80'),
    'q1200_m24x80': (_q12(csr=dict(xbins=24, zbins=80)), 'wake mesh 12 x 40 -> 24 x 80'),
    'q1200_m40x160': (_q12(csr=dict(xbins=40, zbins=160)), 'wake mesh 12 x 40 -> 40 x 160'),
})
# stage 3b: from q1200 + mesh 24 x 80 (= q1200_m24x80), the knobs that did not converge, two levels each,
# and the two kick knobs
M24 = OWN['q1200_m24x80'][0]


def _m24(dep=None, sc=None):
    return dict(M24, dep=dict(M24['dep'], **(dep or {})), sc=dict(M24['sc'], **(sc or {})))


OWN.update({
    'm24_sx1': (_m24(dep=dict(smoothing_sigma=1.0)), 'x smoothing 2 -> 1 bin'),
    'm24_sx05': (_m24(dep=dict(smoothing_sigma=0.5)), 'x smoothing 2 -> 0.5 bin'),
    'm24_cap05': (_m24(dep=dict(smoothing_res_fwhm=0.05)), 'z cap 0.1 -> 0.05 FWHM'),
    'm24_cap025': (_m24(dep=dict(smoothing_res_fwhm=0.025)), 'z cap 0.1 -> 0.025 FWHM'),
    'm24_xlim7': (_m24(dep=dict(xlim=7, xbins=140)), 'x window 5 -> 7 sigma, same cell'),
    'm24_xlim9': (_m24(dep=dict(xlim=9, xbins=180)), 'x window 5 -> 9 sigma, same cell'),
    'm24_kick': (_m24(sc=dict(kick_tol=0.0025)), 'kick_tol 0.005 -> 0.0025'),
    'm24_hexit': (_m24(sc=dict(kick_h_exit=0.05)), 'kick spacing after bend exits 0.1 -> 0.05 m'),
})
# stage 3c: x window 11 sigma, 2.5 cm kicks after bend exits, the x cell vs the x smoothing (200 bins at 1 and
# 2 bins), and the shot noise: disjoint 500k halves at the base smoothing and at 0.5 bin
OWN.update({
    'm24_xlim11': (_m24(dep=dict(xlim=11, xbins=220)), 'x window 5 -> 11 sigma, same cell'),
    'm24_hexit025': (_m24(sc=dict(kick_h_exit=0.025)), 'kick spacing after bend exits 0.1 -> 0.025 m'),
    'm24_x200sx2': (_m24(dep=dict(xbins=200, smoothing_sigma=2.0)), '200 x bins, smoothing 2 bins (= 1 bin of 100)'),
    'm24_x200sx1': (_m24(dep=dict(xbins=200, smoothing_sigma=1.0)), '200 x bins, smoothing 1 bin (= 0.5 bin of 100)'),
    'm24_halfA': (dict(_m24(), half1M='A'), 'random 500k half A'),
    'm24_halfB': (dict(_m24(), half1M='B'), 'complementary 500k half B'),
    'm24_sx05_halfA': (dict(_m24(dep=dict(smoothing_sigma=0.5)), half1M='A'), 'x smoothing 0.5 bin, half A'),
    'm24_sx05_halfB': (dict(_m24(dep=dict(smoothing_sigma=0.5)), half1M='B'), 'x smoothing 0.5 bin, half B'),
})
# stage 3d: the combined candidate C (quantile, 1200 z bins, 24 x 80 mesh, x smoothing 0.1 sigma, z cap 0.025,
# x window 11 sigma at the same cell, kick_tol 0.005, kick_h_exit 0.05) and one-knob checks around it
C = _m24(dep=dict(smoothing_sigma=1.0, smoothing_res_fwhm=0.025, xlim=11, xbins=220), sc=dict(kick_h_exit=0.05))


def _c(dep=None, csr=None, integ=None, sc=None, **kw):
    return dict(C, dep=dict(C['dep'], **(dep or {})), csr=dict(C['csr'], **(csr or {})),
                integ=dict(C['integ'], **(integ or {})), sc=dict(C['sc'], **(sc or {})), **kw)


OWN.update({
    'C': (_c(), 'combined candidate'),
    'C_xlim15': (_c(dep=dict(xlim=15, xbins=300)), 'C, x window 15 sigma'),
    'C_hexit025': (_c(sc=dict(kick_h_exit=0.025)), 'C, 2.5 cm kicks after bend exits'),
    'C_halfA': (_c(half1M='A'), 'C, 500k half A'),
    'C_halfB': (_c(half1M='B'), 'C, 500k half B'),
    'C_m40x160': (_c(csr=dict(xbins=40, zbins=160)), 'C, wake mesh 40 x 160'),
    'C_cap0125': (_c(dep=dict(smoothing_res_fwhm=0.0125)), 'C, z cap 0.0125'),
    'C_sx05': (_c(dep=dict(smoothing_sigma=0.5)), 'C, x smoothing 0.05 sigma'),
})
# stage 4: the integration knobs on C, one per run
OWN.update({
    'C_xtol': (_c(integ=dict(x_adapt_tol=2.5e-4)), "C, x' refinement tolerance 1e-3 -> 2.5e-4"),
    'C_xp200': (_c(integ=dict(xbins=200)), "C, x' nodes 100 -> 200"),
    'C_far400': (_c(integ=dict(far_zbins=400)), 'C, far s columns x2'),
    'C_near': (_c(integ=dict(near_grade=0.025, near_cell=0.125)), 'C, near s cells /2'),
    'C_grades': (_c(integ=dict(drift_causal_grade=0.00125, prev_bend_grade=0.00125)),
                 'C, drift-causal 0.005 and previous-bend 0.02 grades -> 0.00125'),
    'C_fl2': (_c(integ=dict(n_formation_length=2, far_zbins=400)), 'C, n_fl 2 at the same far cell'),
    'C_pre90': (_c(integ=dict(prehistory=90.0)), 'C, prehistory 45 -> 90 m'),
    'C_patch': (_c(integ=dict(near_patch_nr=200, near_patch_nphi=360)), 'C, polar patch nodes x2 each'),
})
# the drift after B2RE vs the x smoothing: is the extra loss at 0.05 sigma shot noise? C and C_sx05 with
# 2M and 4M particles (upsample_beam.py from the same 20k, seed 0: the 1M beam's clones are a subset)
# the x smoothing below 0.05 sigma (the drift after B2RE has not plateaued; not shot noise, 2M/4M runs), with
# the x cell at 0.05 and 0.025 sigma over the same +-11 sigma window
OWN.update({
    'C_sx05b': (_c(dep=dict(xbins=440, smoothing_sigma=1.0)), 'C, x cell 0.05 sigma, smoothing 0.05 sigma'),
    'C_sx025': (_c(dep=dict(xbins=440, smoothing_sigma=0.5)), 'C, x cell 0.05 sigma, smoothing 0.025 sigma'),
    'C_sx025b': (_c(dep=dict(xbins=880, smoothing_sigma=1.0)), 'C, x cell 0.025 sigma, smoothing 0.025 sigma'),
    'C_sx0125': (_c(dep=dict(xbins=880, smoothing_sigma=0.5)), 'C, x cell 0.025 sigma, smoothing 0.0125 sigma'),
})
# C2 = C with the z cap at 0.05 (0.025 roughens the long bunch: the 20k beam's frozen sampling structure); the
# x' band half-width is proportional to the deposition window (bands.py: 0.5 (u_end - u_start) sigma_xi margin),
# so a wider window spreads the same x' nodes over a wider band: scale the x' nodes with the window
C2 = _c(dep=dict(smoothing_res_fwhm=0.05))


def _c2(dep=None, integ=None):
    return dict(C2, dep=dict(C2['dep'], **(dep or {})), integ=dict(C2['integ'], **(integ or {})))


OWN.update({
    'C2': (_c2(), 'C with z cap 0.05'),
    'C2_xp': (_c2(integ=dict(xbins=220)), "C2, x' nodes scaled with the window (220 at 11 sigma)"),
    'C2_x7': (_c2(dep=dict(xlim=7, xbins=140), integ=dict(xbins=140)), "C2, x window 7 sigma, x' nodes 140"),
    'C2_x15': (_c2(dep=dict(xlim=15, xbins=300), integ=dict(xbins=300)), "C2, x window 15 sigma, x' nodes 300"),
})
# smoothness of the final recipe C2_xp: the mesh's x rows reach the sparse +-xi tails (mesh_x_quantile 0.002),
# where the W maps show checkerboards (progress_facet_bc20.md 11e: use ~0.01), and the thin tail arc after
# B2RE is coarsely sampled by 24 x 80; na2's smoother arc has 0.2 sigma x smoothing
C2X = OWN['C2_xp'][0]


def _c3(dep=None, csr=None):
    return dict(C2X, dep=dict(C2X['dep'], **(dep or {})), csr=dict(C2X['csr'], **(csr or {})))


OWN.update({
    'C3': (_c3(csr=dict(mesh_x_quantile=0.01)), 'C2_xp, mesh x rows on the 1% quantiles'),
    'C3_m40': (_c3(csr=dict(mesh_x_quantile=0.01, xbins=40, zbins=160)), 'C3, mesh 40 x 160'),
    'C3_sx2': (_c3(dep=dict(smoothing_sigma=2.0), csr=dict(mesh_x_quantile=0.01)), 'C3, x smoothing 0.2 sigma'),
    'C3_m40_sx2': (_c3(dep=dict(smoothing_sigma=2.0), csr=dict(mesh_x_quantile=0.01, xbins=40, zbins=160)),
                   'C3, mesh 40 x 160, x smoothing 0.2 sigma'),
})
# 1D on the final recipe's kick schedule (C2_xp: KP_REF with kick_h_exit 0.05): the old line density
# (peak bins, 20 per FWHM, Savitzky-Golay 2) and the 2D recipe's z smoothing (csr1d.py smooth_frac: Gaussian,
# 26/1200 of the quantile window, capped at smooth_res_fwhm of the peak FWHM)
D1 = dict(cls='1d', beam=B1M, sc=dict(C2X['sc']))
OWN.update({
    'd1_ref': (dict(D1, csr1d=dict(bin_mode='peak', bins_per_fwhm=20)), '1D, peak bins 20/FWHM, Savitzky-Golay 2'),
    'd1_g': (dict(D1, csr1d=dict(bin_mode='peak', bins_per_fwhm=20, smooth_frac=26 / 1200, smooth_res_fwhm=0.05)),
             '1D, the 2D recipe z smoothing'),
    'd1_g_half': (dict(D1, csr1d=dict(bin_mode='peak', bins_per_fwhm=20, smooth_frac=13 / 1200, smooth_res_fwhm=0.05)),
                  '1D, half the 2D recipe z smoothing'),
    'd1_g_cap025': (dict(D1, csr1d=dict(bin_mode='peak', bins_per_fwhm=20, smooth_frac=26 / 1200,
                                        smooth_res_fwhm=0.025)), '1D, the 2D recipe z smoothing, cap 0.025'),
})
# the chirp scan (2026-12-15): Sergei's beam with its linear chirp scaled by f (chirp.py, the same
# definition as tao_bc20.py's chirp runs), 2D with the final recipe C3_m40, 2D without the transverse
# force, 1D with the 2D recipe's z smoothing (d1_g), and CSR off (the emittance reference)
SCAN_F = (0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10)
C3M = OWN['C3_m40'][0]
for _f in SCAN_F:
    _b = f'input/facet_bc20_beam_1000000_chirp{_f:.3f}.txt'
    OWN[f'scan_2d_f{_f:.3f}'] = (dict(C3M, beam=_b), f'scan: 2D, chirp x {_f:.2f}')
    OWN[f'scan_2dnoT_f{_f:.3f}'] = (dict(C3M, beam=_b, transverse=0), f'scan: 2D without the transverse force, chirp x {_f:.2f}')
    OWN[f'scan_1d_f{_f:.3f}'] = (dict(OWN['d1_g'][0], beam=_b), f'scan: 1D, chirp x {_f:.2f}')
    OWN[f'scan_off_f{_f:.3f}'] = (dict(OWN['d1_g'][0], beam=_b, csr=dict(compute_CSR=0, apply_CSR=0)),
                                  f'scan: CSR off, chirp x {_f:.2f}')
for _n in (2, 4):
    _b = f'input/facet_bc20_beam_{_n}000000.txt'
    OWN[f'C_{_n}M'] = (_c(beam=_b), f'C with {_n}M particles')
    OWN[f'C_sx05_{_n}M'] = (_c(dep=dict(smoothing_sigma=0.5), beam=_b), f'C, x smoothing 0.05 sigma, {_n}M particles')
# name: (variant, what it tests)
LADDER = {
    'na2': (entry(), 'nominal'),
    # deposition
    'na2_dep800': (entry(dep=dict(xbins=800, zbins=2400, smoothing_sigma=16.0, smoothing_sigma_z=52.0)),
                   'deposition grid x2, same physical smoothing'),
    'na2_sx4': (entry(dep=dict(smoothing_sigma=4.0)), 'x smoothing halved (8 -> 4 bins)'),
    'na2_cap05': (entry(dep=dict(smoothing_res_fwhm=0.05)), 'z smoothing cap 0.1 -> 0.05 FWHM'),
    'na2_xlim7': (entry(dep=dict(xlim=7, xbins=560)), 'x window 5 -> 7 sigma, same x cell'),
    'na2_margin4': (entry(dep=dict(frame_margin=0.4)), 'frame margin 0.1 -> 0.4'),
    'na2_curv5': (entry(dep=dict(curv_zlim=5.0)), 'curvature window 4 -> 5 sigma'),
    'na2_peak': (entry(dep=dict(frame='peak', peak_halfwidth=3.0, peak_taper=2.0)), 'peak frame instead of quantile'),
    # wake mesh
    'na2_mesh80x320': (entry(mesh=dict(xbins=80, zbins=320)), 'wake mesh x2 in both axes'),
    # integration
    'na2_xp200': (entry(integ=dict(xbins=200)), "x' nodes 100 -> 200"),
    'na2_xtol': (entry(integ=dict(x_adapt_tol=2.5e-4)), "x' refinement tolerance 1e-3 -> 2.5e-4"),
    'na2_far400': (entry(integ=dict(far_zbins=400)), 'far s columns x2'),
    'na2_near': (entry(integ=dict(near_grade=0.0125, near_cell=0.125)), 'near s cells /2'),
    'na2_grades': (entry(integ=dict(drift_causal_grade=0.000625, prev_bend_grade=0.000625)),
                   'drift-causal and previous-bend grades /2'),
    'na2_fl2': (entry(integ=dict(n_formation_length=2, far_zbins=400)), 'n_fl 1 -> 2 at the same far cell'),
    'na2_pre90': (entry(integ=dict(prehistory=90.0)), 'prehistory 45 -> 90 m'),
    # kicks
    'na2_kick': (entry(sc=dict(kick_tol=0.00125)), 'kick_tol 0.005 -> 0.00125'),
    'na2_hexit': (entry(sc=dict(kick_h_exit=0.05)), 'kick spacing after bend exits 0.1 -> 0.05 m'),
    # shot noise: disjoint halves of the 1M beam (charge kept); the 1M beam is upsampled from 20k
    'na2_halfA': (entry(half1M='A'), 'random 500k half A'),
    'na2_halfB': (entry(half1M='B'), 'complementary 500k half B'),
}
LADDER.update(OWN)
for k, (v, _) in LADDER.items():
    RD.RUNS[k] = v

_config = RD.config


def config(name):
    r = RD.RUNS[name]
    f = _config(name)
    cfg = yaml.safe_load(open(f))
    cfg['CSR_computation'].update(GPU)
    if r.get('half1M'):
        import numpy as np
        src = cfg['input_beam']['beamfile']
        full = np.loadtxt(src)
        idx = np.sort(np.random.default_rng(0).permutation(full.shape[0])[:full.shape[0] // 2])
        if r['half1M'] == 'B':
            idx = np.setdiff1d(np.arange(full.shape[0]), idx)
        dst = os.path.join(RD.OUT, 'inputs', f'facet_bc20_beam_1M_half{r["half1M"]}.txt')
        if not os.path.exists(dst):
            np.savetxt(dst, full[idx])
        cfg['input_beam']['beamfile'] = dst
    yaml.safe_dump(cfg, open(f, 'w'), sort_keys=False)
    return f


if __name__ == '__main__':
    if '--list' in sys.argv:
        for k, (_, what) in LADDER.items():
            print(f'{k:16s} {what}')
        sys.exit()
    RD.OUT = os.path.join(RD.ROOT, 'test', 'benchmark_results', 'facet_bc20', 'runs_gpu')
    os.makedirs(os.path.join(RD.OUT, 'inputs'), exist_ok=True)
    RD.config = config
    for name in sys.argv[1:]:
        RD.main(name)
