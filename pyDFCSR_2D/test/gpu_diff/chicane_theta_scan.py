"""
Is the 2D chicane gradient at chirp scale f the derivative of what the code computes? At f: one
autodiff run (records the structure), central differences with the structure replayed (theta +- 1e-4),
and free-structure forward runs at theta (1 + d) for the given d (default +-0.5, 1, 2%).

    python chicane_theta_scan.py <f> [--compile] [--d 0.005,0.01,0.02]
Appends to benchmark_results/gpu_diff/chicane_chirp_scan.txt.
"""
import contextlib, io, os, sys, tempfile
import numpy as np, yaml, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chicane_gradients as CG
from pyDFCSR_2D import CSR2D
from pyDFCSR_2D.torch_backend.diff import CSR2DDiff

DEV = 'cuda'


def log(msg):
    print(msg, flush=True)
    open(os.path.join(CG.OUT, 'chicane_chirp_scan.txt'), 'a').write(msg + '\n')


def main():
    f = float(sys.argv[1])
    ds = [float(v) for v in (sys.argv[sys.argv.index('--d') + 1].split(',') if '--d' in sys.argv else ['0.005', '0.01', '0.02'])]
    with tempfile.TemporaryDirectory() as tmp:
        cfgf = CG.config(tmp, 20000)
        cfg = yaml.safe_load(open(cfgf))
        if '--fine' in sys.argv:                 # finer integration only (progress_gpu.md 23)
            cfg['CSR_integration'].update(xbins=200, zbins=400, far_zbins=400)
            yaml.safe_dump(cfg, open(cfgf, 'w'))
        bf = cfg['input_beam']['distgen_input_file']
        beam = yaml.safe_load(open(bf))
        beam['transforms']['s1']['shear_coefficient']['value'] = -180.0 * f
        yaml.safe_dump(beam, open(bf, 'w'))
        with contextlib.redirect_stdout(io.StringIO()):
            ref = CSR2D(input_file=cfgf)
        p0 = ref.beam.particle
        c0 = torch.as_tensor(np.stack([p0.x, p0.px, p0.y, p0.py, p0.z, p0.pz])).to(DEV)
        E0 = ref.beam.init_energy

        def run(theta, grad=False, structure=None):
            th = torch.tensor(theta, dtype=torch.float64, device=DEV, requires_grad=grad)
            params = {}
            for b, (sgn, edge) in CG.BENDS.items():
                params[(b, 'angle')] = sgn * th
                params[(b, edge)] = sgn * th
            ctx = contextlib.nullcontext() if grad else torch.no_grad()
            with ctx, contextlib.redirect_stdout(io.StringIO()):
                d = CSR2DDiff(input_file=cfgf, coords=c0.clone(), params=params, device=DEV, checkpoint=grad,
                              structure=structure)
                d.run()
            dE = (d.tp.pz.mean() - c0[5].mean()) * E0 / 1e3
            g = float(torch.autograd.grad(dE, (th,))[0]) if grad else None
            return float(dE), g, d.record, len(d.structure)
        e0, g0, rec, nk = run(CG.THETA0, grad=True)
        log(f'  [theta check f = {f:g}{" fine" if "--fine" in sys.argv else ""}] 2D <dE> = {e0:.4f} keV, autodiff d<dE>/dtheta = {g0:+.5e} keV/rad, {nk} kicks')
        h = 1e-4
        ep = run(CG.THETA0 * (1 + h), structure=rec)[0]
        em = run(CG.THETA0 * (1 - h), structure=rec)[0]
        log(f'  [theta check f = {f:g}{" fine" if "--fine" in sys.argv else ""}] replayed structure, theta +-{h:g}: {(ep - em) / (2 * h * CG.THETA0):+.5e} keV/rad')
        for dd in ds:
            vp, _, _, kp = run(CG.THETA0 * (1 + dd))
            vm, _, _, km = run(CG.THETA0 * (1 - dd))
            log(f'  [theta check f = {f:g}{" fine" if "--fine" in sys.argv else ""}] free structure, theta +-{100 * dd:g}%: <dE> {vm:.4f} / {e0:.4f} / {vp:.4f} keV '
                f'({km}/{nk}/{kp} kicks) -> central {(vp - vm) / (2 * dd * CG.THETA0):+.4e}, '
                f'left {(e0 - vm) / (dd * CG.THETA0):+.4e}, right {(vp - e0) / (dd * CG.THETA0):+.4e} keV/rad')


if __name__ == '__main__':
    main()
