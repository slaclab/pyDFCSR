"""
Where the time goes in a BC20 run on the GPU (Indranil's b176_v2, the run_bc20_gpu.py settings):
timing wrappers around every stage, synchronising the GPU at each boundary; no code is changed.

  per kick:  layout (GPU band solves, batched near-adapt, the rest), evaluation (base pass, x'
             refinement rounds, polar patch), mesh construction, kick application
  per step:  tracking, the numba deposit, the history update (append, thinning, truncation,
             interpolant), statistics

    CC=$CONDA_PREFIX/bin/gcc python profile_bc20.py [stop_s] [--deposit]     (--deposit: torch_deposit)
    mpirun -np 8 python profile_bc20.py [stop_s] --deposit --mpi            (ranks sharing the GPU; rank 0 prints)
"""
import collections
import contextlib
import io
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'bc20_indranil'))
import run_indranil as RI  # noqa: E402


def main(stop_s):
    import torch
    from pyDFCSR_2D import CSR2D
    from pyDFCSR_2D import layout as LY
    from pyDFCSR_2D.torch_backend import evaluate as EV
    from pyDFCSR_2D.torch_backend import bands_t as BT
    from pyDFCSR_2D.torch_backend import near_adapt_t as NA
    T = collections.defaultdict(float)
    N = collections.Counter()
    sync = torch.cuda.synchronize

    def timed(key, fn):
        def w(*a, **k):
            sync()
            t0 = time.time()
            r = fn(*a, **k)
            sync()
            T[key] += time.time() - t0
            N[key] += 1
            return r
        return w
    # kick internals
    EV.TorchWake._layouts = timed('kick: layout (all)', EV.TorchWake._layouts)
    EV.TorchWake._weighted_columns = timed('kick: eval base pass', EV.TorchWake._weighted_columns)
    EV.TorchWake._refine = timed('kick: eval x\' refinement', EV.TorchWake._refine)
    EV.TorchWake._patch = timed('kick: eval polar patch', EV.TorchWake._patch)
    BT.BandSolver.solve = timed('kick: layout / GPU band solves', BT.BandSolver.solve)
    NA.near_adapt_batch = timed('kick: layout / near-adapt batch', NA.near_adapt_batch)
    CSR2D.get_CSR_mesh = timed('kick: mesh construction', CSR2D.get_CSR_mesh)
    # finer split of the two CPU-heavy pieces (step 2 of the CPU-layout port)
    EV.TorchWake._columns = timed("kick: eval x' refinement / GPU column sums", EV.TorchWake._columns)
    EV._select = timed("kick: eval x' refinement / selection (numpy)", EV._select)
    NA._scan = timed('kick: layout / near-adapt / scan (band solve + density)', NA._scan)
    NA._final_nodes = timed('kick: layout / near-adapt / final nodes (numba)', NA._final_nodes)
    CSR2D._comoving_fields = timed('kick: layout / numba density lookups (_comoving_fields)', CSR2D._comoving_fields)
    from pyDFCSR_2D import layout as LYm
    LYm.LayoutMixin._drive_many = timed('kick: layout / _drive_many (generators)', LYm.LayoutMixin._drive_many)
    CSR2D._torch_wakes = timed('kick: wake mesh (total)', CSR2D._torch_wakes)
    # per step
    from pyDFCSR_2D.beams import Beam
    from pyDFCSR_2D.deposit_smooth import DF_tracker_comoving as DT
    Beam.track = timed('step: tracking', Beam.track)
    Beam.apply_wakes = timed('kick: kick application', Beam.apply_wakes)
    DT.get_DF = timed('step: deposit (get_DF)', DT.get_DF)
    CSR2D._record_snapshot = timed('step: snapshot (deposit + history)', CSR2D._record_snapshot)
    CSR2D.update_statistics = timed('step: statistics', CSR2D.update_statistics)
    CSR2D._kick = timed('kick: total', CSR2D._kick)

    mpi = '--mpi' in sys.argv
    if mpi:
        from mpi4py import MPI
        rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
        torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '1'))))
    else:
        rank, size = 0, 1
    f = None
    if rank == 0:                          # one rank writes the config, the others read it
        f = RI.config('b176_v2')
        cfg = yaml.safe_load(open(f))
        cfg['CSR_computation'].update(backend='torch', device='cuda', torch_compile=True, torch_bands=True,
                                      torch_deposit='--deposit' in sys.argv, write_wakes=False)
        yaml.safe_dump(cfg, open(f, 'w'), sort_keys=False)
    if mpi:
        f = MPI.COMM_WORLD.bcast(f, root=0)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        sim = CSR2D(input_file=f, parallel=mpi)
    t_init = time.time() - t0
    # the first kicks compile the integrand: run them, then reset the clocks
    with contextlib.redirect_stdout(io.StringIO()):
        t0 = time.time()
        sim.run(stop_time=stop_s)
        wall = time.time() - t0
    if mpi:
        MPI.COMM_WORLD.Barrier()
        mem = MPI.COMM_WORLD.gather(torch.cuda.max_memory_allocated() / 2 ** 30, root=0)
        lay = MPI.COMM_WORLD.gather(T['kick: layout (all)'], root=0)
        if rank != 0:
            return
        print(f'{size} MPI ranks sharing the GPU; peak GPU memory per rank {min(mem):.1f}-{max(mem):.1f} GB; '
              f'layout time per rank {min(lay):.0f}-{max(lay):.0f} s')
    nk = N['kick: total']
    ns = N['step: statistics']
    print(f'BC20 b176_v2 on the GPU to s = {sim.beam.position:.2f} m: {ns} steps, {nk} kicks, '
          f'run {wall:.0f} s (setup incl. the 1D kick-placement pre-pass {t_init:.0f} s)')
    print(f'{"stage":42s} {"total [s]":>10s} {"calls":>7s} {"per kick/step [s]":>18s}')
    for k in sorted(T, key=lambda k: (not k.startswith('kick'), -T[k])):
        per = T[k] / (nk if k.startswith('kick') else ns)
        print(f'{k:42s} {T[k]:10.1f} {N[k]:7d} {per:18.3f}')


if __name__ == '__main__':
    RI.OUT = os.path.join(RI.ROOT, 'test', 'benchmark_results', 'bc20_indranil', 'runs_gpu')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    main(float(args[0]) if args else 20.0)
