"""
Why is the backward pass of the dipole check (dipole_physics.py) 26-30x its forward pass, when the
chicane's was 0.6x (progress_gpu.md 10)? The coarse 20k dipole, one observable (<W>_exit), forward +
backward timed with CSR_computation.torch_deterministic on and off, then (--prof) torch.profiler
on the backward pass of the slow mode: the top operators by CUDA time.

    python profile_backward.py [N] [--device cuda] [--prof] [--modes det,nodet]
Appends to benchmark_results/gpu_diff/profile_backward.txt.
"""
import contextlib
import io
import os
import sys
import tempfile
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dipole_physics as D  # noqa: E402


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(D.OUT, 'profile_backward.txt'), 'a') as fh:
        fh.write(msg + '\n')


def main():
    import torch
    from pyDFCSR_2D.torch_backend.beam_param import BeamFromParams
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    args = [a for a in sys.argv[1:] if not a.startswith('--') and a not in (D.DEVICE,)]
    modes = (sys.argv[sys.argv.index('--modes') + 1] if '--modes' in sys.argv else 'det,nodet').split(',')
    args = [a for a in args if a != ','.join(modes)]
    n = int(args[0]) if args else 20000
    dev = D.DEVICE
    gen = BeamFromParams(n, eps_x=D.EPSX, beta_x=D.SIGX ** 2 / D.EPSX, eps_y=D.EPSX, beta_y=10.0,
                         sigma_z=D.SIGZ, sigma_pz=1e-5, device=dev)
    log(f'\n=== backward profile {time.strftime("%Y-%m-%d %H:%M")}: dipole, N = {n}, {D.RES}, sigma_x = {D.SIGX:g}, device {dev}{" compiled" if "--compile" in sys.argv else ""}')
    with tempfile.TemporaryDirectory() as tmp:
        f = D.config(tmp, n)['2d']
        for mode in modes:
            cfg = yaml.safe_load(open(f))
            cfg['CSR_computation']['torch_deterministic'] = (mode == 'det')
            cfg['CSR_computation']['torch_compile'] = '--compile' in sys.argv
            fm = os.path.join(tmp, f'cfg_{mode}.yaml')
            yaml.safe_dump(cfg, open(fm, 'w'))
            th = torch.tensor(D.THETA0, dtype=torch.float64, device=dev, requires_grad=True)
            sz = torch.tensor(D.SIGZ, dtype=torch.float64, device=dev, requires_grad=True)
            c = gen.beam({'sigma_z': sz})
            torch.cuda.synchronize() if dev.startswith('cuda') else None
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                d = CSR2DDiff(input_file=fm, coords=c, params={('B', 'angle'): th}, device=dev, checkpoint=True)
                d.run()
            W, _, _ = D.observables_2d(d, c)
            torch.cuda.synchronize() if dev.startswith('cuda') else None
            t1 = time.time()
            prof = None
            if '--prof' in sys.argv and mode == modes[0]:
                from torch.profiler import ProfilerActivity, profile
                acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.startswith('cuda') else [])
                with profile(activities=acts, record_shapes='--stack' in sys.argv) as prof:
                    g = torch.autograd.grad(W, (th, sz))
                    torch.cuda.synchronize() if dev.startswith('cuda') else None
            else:
                g = torch.autograd.grad(W, (th, sz))
                torch.cuda.synchronize() if dev.startswith('cuda') else None
            t2 = time.time()
            log(f'  [{mode}] forward {t1 - t0:.1f} s, backward {t2 - t1:.1f} s ({(t2 - t1) / (t1 - t0):.1f}x)'
                f'{"  (profiled)" if prof is not None else ""}; <W> = {float(W):.8g}, dW/dtheta = {float(g[0]):.8e}, '
                f'dW/dsigma_z = {float(g[1]):.8e}')
            if prof is not None:
                key = 'self_cuda_time_total' if dev.startswith('cuda') else 'self_cpu_time_total'
                if '--stack' in sys.argv:
                    ev = [e for e in prof.key_averages(group_by_input_shape=True) if e.key == 'aten::_index_put_impl_']
                    ev.sort(key=lambda e: -getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0)))
                    for e in ev[:8]:
                        t = getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0))
                        log(f'  index_put {t / 1e6:7.2f} s, {e.count} calls, shapes {e.input_shapes}')
                else:
                    log(prof.key_averages().table(sort_by=key, row_limit=25))
            del d


if __name__ == '__main__':
    main()
