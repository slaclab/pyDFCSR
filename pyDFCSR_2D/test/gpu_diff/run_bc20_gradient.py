"""
The first gradient of a real BC20 run: Indranil's b176_v2 (L1-17.6284 beam, the recommended recipe) on
the GPU, a random subsample of N particles of the 1e6 beam (same total charge), BeamTransform knobs of
the initial beam (chirp, z_scale, espread_scale, the 9 current-profile knots), CSR2DDiff with segment
checkpointing; loss = the mean energy change at the end (MeV).

    CC=$CONDA_PREFIX/bin/gcc python run_bc20_gradient.py [N] [k] [--stop s]
Appends to benchmark_results/gpu_diff/bc20_gradient.txt.
"""
import contextlib
import io
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_bc20_gpu as G  # noqa: E402

OUT = os.path.join(HERE, '..', 'benchmark_results', 'gpu_diff')


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, 'bc20_gradient.txt'), 'a') as fh:
        fh.write(msg + '\n')


def main():
    import torch
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D.torch_backend.beam_param import BeamTransform
    from pyDFCSR_2D.torch_backend.diff import CSR2DDiff
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    stop = float(sys.argv[sys.argv.index('--stop') + 1]) if '--stop' in sys.argv else None
    if stop is not None:
        args.remove(sys.argv[sys.argv.index('--stop') + 1])
    n = int(args[0]) if args else 200000
    k = int(args[1]) if len(args) > 1 else 42
    dev = 'cuda'
    G.RI.OUT = os.path.join(G.RI.ROOT, 'test', 'benchmark_results', 'bc20_indranil', 'runs_gradient')
    os.makedirs(G.RI.OUT, exist_ok=True)
    G.GPU.update(torch_deposit=True)
    if '--nocompile' in sys.argv:
        G.GPU.update(torch_compile=False)
    f = G.config('b176_v2')
    cfg = yaml.safe_load(open(f))
    cfg['CSR_computation'].update(write_wakes=False)
    yaml.safe_dump(cfg, open(f, 'w'), sort_keys=False)
    with contextlib.redirect_stdout(io.StringIO()):
        ref = CSR2D(input_file=f)
    p0 = ref.beam.particle
    full = np.stack([p0.x, p0.px, p0.y, p0.py, p0.z, p0.pz])
    idx = np.sort(np.random.default_rng(0).choice(full.shape[1], n, replace=False))
    base = torch.as_tensor(full[:, idx])
    E0 = ref.beam.init_energy
    del ref
    bt = BeamTransform(base, device=dev)
    c = bt.beam()
    pz0 = float(c[5].detach().mean())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        d = CSR2DDiff(input_file=f, coords=c, device=dev, checkpoint=True, segment=k)
        d.run(stop_time=stop) if stop is not None else d.run()
    t1 = time.time()
    loss = lambda tp: (tp.pz.mean() - pz0) * E0 / 1e6                              # <dE> [MeV]
    if '--prof' in sys.argv:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            L = d.segment_gradient(loss, coords=c)
            torch.cuda.synchronize()
        ev = sorted(prof.key_averages(group_by_input_shape=True), key=lambda e: -getattr(e, 'self_device_time_total', 0))
        tot = sum(getattr(e, 'self_device_time_total', 0) for e in ev)
        log(f'  [prof] total self CUDA time {tot / 1e6:.1f} s; top operators by input shape:')
        for e in ev[:12]:
            log(f'    {e.key[:40]:40s} {getattr(e, "self_device_time_total", 0) / 1e6:8.1f} s  {e.count:7d} calls  {str(e.input_shapes)[:120]}')
    else:
        L = d.segment_gradient(loss, coords=c)
    t2 = time.time()
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    g = {key: bt.params[key].grad for key in ('chirp', 'z_scale', 'espread_scale', 'profile_knots')}
    log(f'\n=== BC20 gradient {time.strftime("%Y-%m-%d %H:%M")}: b176_v2, N = {n} of 1e6, k = {k}, to s = '
        f'{float(d.beam.position):.2f} m, {len(d.structure)} kicks, {len(d._bounds)} stored beams')
    log(f'  forward (no graph) {t1 - t0:.0f} s, segmented gradient {t2 - t1:.0f} s, peak GPU memory {mem:.2f} GB')
    log(f'  <dE> = {float(L):.5f} MeV; d<dE>/dchirp = {float(g["chirp"]):.5e} MeV m, d/dz_scale = {float(g["z_scale"]):.5e} MeV, '
        f'd/despread_scale = {float(g["espread_scale"]):.5e} MeV')
    log('  d<dE>/d(profile knot) at w = ' + ', '.join(f'{float(w):+.0f}: {float(v):+.3e}' for w, v in zip(bt.knot_w, g['profile_knots'])))


if __name__ == '__main__':
    main()
