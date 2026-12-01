"""
Is the 4.5x gap between the 1D and 2D chicane gradients d<dE>/dtheta (progress_gpu.md 13) the
physics of the tilted compressed beam? The coarse 20k chicane of chicane_gradients.py with the
initial z:pz shear scaled by f (1: the benchmark's -180 GeV/c/m, h = -36 /m; 0: no compression, a thin
untilted beam), theta on all four bends. Per f: <dE>, d<dE>/dtheta in 2D (CSR2DDiff) and 1D (CSR1DDiff).

    python chicane_chirp_scan.py [f ...] [--device cuda] [--n 20000]
Appends to benchmark_results/gpu_diff/chicane_chirp_scan.txt.
"""
import contextlib
import io
import os
import sys
import tempfile
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chicane_gradients as CG  # noqa: E402


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(CG.OUT, 'chicane_chirp_scan.txt'), 'a') as fh:
        fh.write(msg + '\n')


def main():
    import torch
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    from pyDFCSR_2D.torch_backend.csr1d_diff import CSR1DDiff
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 20000
    skip = {CG.DEVICE, str(n)}
    fs = [float(a) for a in sys.argv[1:] if not a.startswith('--') and a not in skip] or [1.0, 0.5, 0.25, 0.0]
    log(f'\n=== chicane chirp scan {time.strftime("%Y-%m-%d %H:%M")}: N = {n}, device {CG.DEVICE}, f = {fs}')
    log('  f      h [1/m]   2D <dE> [keV]  2D d/dtheta [keV/rad]  1D <dE>   1D d/dtheta    ratio dE  ratio grad   time')
    for f in fs:
        with tempfile.TemporaryDirectory() as tmp:
            cfgf = CG.config(tmp, n)
            cfg = yaml.safe_load(open(cfgf))
            bf = cfg['input_beam']['distgen_input_file']
            beam = yaml.safe_load(open(bf))
            beam['transforms']['s1']['shear_coefficient']['value'] = -180.0 * f
            yaml.safe_dump(beam, open(bf, 'w'))
            cfg1 = dict(cfg, CSR_1D=dict(kick_interp='linear'))
            f1 = os.path.join(tmp, 'cfg1d.yaml')
            yaml.safe_dump(cfg1, open(f1, 'w'))
            with contextlib.redirect_stdout(io.StringIO()):
                ref = CSR2D(input_file=cfgf)
            p0 = ref.beam.particle
            c0 = torch.as_tensor(np.stack([p0.x, p0.px, p0.y, p0.py, p0.z, p0.pz])).to(CG.DEVICE)
            E0 = ref.beam.init_energy
            h = float(np.polyfit(p0.z, p0.pz, 1)[0])
            out = {}
            t0 = time.time()
            for model, cls, fi in (('2d', CSR2DDiff, cfgf), ('1d', CSR1DDiff, f1)):
                th = torch.tensor(CG.THETA0, dtype=torch.float64, device=CG.DEVICE, requires_grad=True)
                params = {}
                for b, (sgn, edge) in CG.BENDS.items():
                    params[(b, 'angle')] = sgn * th
                    params[(b, edge)] = sgn * th
                with contextlib.redirect_stdout(io.StringIO()):
                    d = cls(input_file=fi, coords=c0.clone(), params=params, device=CG.DEVICE, checkpoint=True)
                    d.run()
                dE = (d.tp.pz.mean() - c0[5].mean()) * E0 / 1e3
                g, = torch.autograd.grad(dE, (th,))
                out[model] = (float(dE), float(g))
                del d
            (e2, g2), (e1, g1) = out['2d'], out['1d']
            log(f'  {f:<5g}  {h:+8.2f}   {e2:12.3f}   {g2:+14.5e}      {e1:9.3f}  {g1:+12.5e}   {e2 / e1:7.3f}   {g2 / g1:7.3f}   {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
