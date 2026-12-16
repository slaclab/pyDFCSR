"""Optics at the FACET-II diagnostics downstream of BC20 in Sergei's lattice (for the chirp-scan observables)."""
import os, shutil, tempfile
import numpy as np
from pytao import Tao
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'example', 'bmad_Wchicane_Sergei', 'S2E_reference', 'E320_17418_2026-10-19')
tmp = tempfile.mkdtemp()
shutil.copy(os.path.join(SRC, 'lattice.bmad'), tmp)
tao = Tao(f"-lat {tmp}/lattice.bmad -noplot -noinit")
i0 = tao.ele_head('ENDBC20')['ix_ele']
n = tao.lat_list('*', 'ele.ix_ele').max() if hasattr(tao.lat_list('*', 'ele.ix_ele'), 'max') else None
names = tao.lat_list('*', 'ele.name'); keys = tao.lat_list('*', 'ele.key'); s = tao.lat_list('*', 'ele.s')
ix = tao.lat_list('*', 'ele.ix_ele')
print(f'{"element":12s} {"key":12s} {"s-s_END":>8s} {"beta_x":>7s} {"beta_y":>7s} {"eta_x":>8s} {"eta_y":>8s} {"R16":>8s} {"R36":>8s} {"R56[mm]":>8s} {"R11":>7s} {"R12":>7s}')
s_end = tao.ele_head('ENDBC20')['s']
for i, nm, k, ss in zip(ix, names, keys, s):
    if i <= i0:
        continue
    if not (k in ('Monitor', 'Instrument', 'Crab_Cavity', 'Rfcavity', 'Lcavity', 'Sbend', 'Marker') and
            (k != 'Marker' or nm in ('PENT', 'MIP', 'PEXT', 'END'))):
        continue
    tw = tao.ele_twiss(str(i))
    m = tao.matrix('ENDBC20', str(i))['mat6']
    print(f'{nm:12s} {k:12s} {ss - s_end:8.2f} {tw["beta_a"]:7.2f} {tw["beta_b"]:7.2f} {tw["eta_x"]:8.4f} {tw["eta_y"]:8.4f} '
          f'{m[0][5]:8.4f} {m[2][5]:8.4f} {m[4][5]*1e3:8.3f} {m[0][0]:7.3f} {m[0][1]:7.3f}')
shutil.rmtree(tmp)
