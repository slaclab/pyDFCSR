"""Free-structure slope of the recipe at 400 x' nodes, chirp x 0.25, for smaller steps H (progress_gpu.md 26)."""
import os, sys, tempfile, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chicane_structure_attrib as A, chicane_recipe_scan as S
from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
with tempfile.TemporaryDirectory() as tmp:
    f = S.config(tmp, 0.25); cfg = yaml.safe_load(open(f)); cfg['CSR_integration']['xbins'] = 400
    yaml.safe_dump(cfg, open(f, 'w')); c0, E0 = S.initial_beam(f); th = S.THETA0
    for H in (0.0025, 0.001):
        ep = S.run_free(CSR2DDiff, f, c0, E0, th * (1 + H))[0]; em = S.run_free(CSR2DDiff, f, c0, E0, th * (1 - H))[0]
        print(f'recipe_x400 free slope at +-{H:.2%}: {(ep - em) / (2 * H * th):+.4e} keV/rad', flush=True)
