"""
Which adaptive part of the current recipe makes the frozen-structure slope differ from the slope of
the curve (progress_gpu.md 25: 1.79x at chirp x 0.25)? For variants of the recipe of
chicane_recipe_scan.py with one adaptive part switched off, at theta_0 and chirp x F:
  frozen slope: a recording forward run, then central differences with the structure replayed
                (theta +- 1e-4; equal to autodiff to 2e-3, progress_gpu.md 25), so no backward pass;
  free slope:   central differences of free-structure runs at theta (1 +- 0.5%).

    CC=$CONDA_PREFIX/bin/gcc python chicane_structure_attrib.py <variant> ... [--f 0.25] [--n 200000]
Variants: recipe, rms, uniform_mesh, no_xrefine, no_near_adapt, no_prehistory.
Appends to benchmark_results/gpu_diff/chicane_structure_attrib.txt (+ .json).
"""
import json
import os
import sys
import tempfile
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chicane_recipe_scan as S  # noqa: E402

OUT = S.OUT
F = S.opt('--f', 0.25, float)
VARIANTS = {
    'recipe': {},
    'rms': {'particle_deposition': {'frame': 'rms', 'smoothing_sigma_z': None, 'smoothing_res_fwhm': None}},
    'uniform_mesh': {'CSR_computation': {'mesh_mode': 'uniform', 'mesh_x_quantile': None}},
    'no_xrefine': {'CSR_integration': {'near_adapt_x': False}},
    'no_near_adapt': {'CSR_integration': {'near_adapt': False, 'near_adapt_x': False}},
    'no_prehistory': {'CSR_integration': {'prehistory': 0.0}},
}


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, 'chicane_structure_attrib.txt'), 'a') as fh:
        fh.write(msg + '\n')


def main():
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    names = [a for a in sys.argv[1:] if a in VARIANTS]
    for name in names:
        with tempfile.TemporaryDirectory() as tmp:
            f = S.config(tmp, F)
            cfg = yaml.safe_load(open(f))
            for blk, kv in VARIANTS[name].items():
                for k, v in kv.items():
                    if v is None:
                        cfg[blk].pop(k, None)
                    else:
                        cfg[blk][k] = v
            yaml.safe_dump(cfg, open(f, 'w'))
            c0, E0 = S.initial_beam(f)
            t0 = time.time()
            th = S.THETA0
            e0, d0 = S.run_free(CSR2DDiff, f, c0, E0, th)
            rec = d0.record
            del d0
            h = 1e-4
            ep = S.run_free(CSR2DDiff, f, c0, E0, th * (1 + h), structure=rec)[0]
            em = S.run_free(CSR2DDiff, f, c0, E0, th * (1 - h), structure=rec)[0]
            frozen = (ep - em) / (2 * h * th)
            H = 0.005
            fp = S.run_free(CSR2DDiff, f, c0, E0, th * (1 + H))[0]
            fm = S.run_free(CSR2DDiff, f, c0, E0, th * (1 - H))[0]
            free = (fp - fm) / (2 * H * th)
            log(f'  [{name:13s} f={F:g}] <dE>(theta0) = {e0:9.3f} keV; frozen slope {frozen:+.4e}, free slope {free:+.4e} '
                f'keV/rad; frozen/free = {frozen / free:.3f}  ({time.time() - t0:.0f} s)')
            res = os.path.join(OUT, 'chicane_structure_attrib.json')
            data = json.load(open(res)) if os.path.exists(res) else []
            data.append(dict(variant=name, f=F, dE=e0, frozen=frozen, free=free, n=S.N))
            json.dump(data, open(res, 'w'), indent=1)


if __name__ == '__main__':
    main()
