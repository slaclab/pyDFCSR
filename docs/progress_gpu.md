# GPU and differentiable pyDFCSR (branch `gpu_diff`)

Plan: PyTorch, float64 everywhere; develop on the Mac CPU, production on S3DF NVIDIA GPUs (MPS has no
float64, and the ±∂ρ/∂x cancellation of the integrand needs it); gradients end-to-end with respect to
lattice/beam parameters and the initial particle coordinates. The numba path stays the reference.
Phases: P1 torch wake evaluator, P2 layout in torch, P3 differentiable pieces (deposit, geometry,
kicks, tracking), P4 end-to-end gradients, P5 S3DF.

## 1. P1: the wake evaluator in torch (2026-11-27)

**How it works.** A wake-mesh point's integral is a sum over quadrature nodes, and the nodes are
decided before any integrand is known, except for the x′ refinement, which looks at integrand
values. So the work splits in two:

- **Layout** (numpy, unchanged code): `WakeMixin.wake_layout(s, x)` returns, per s′ region, the s′
  nodes, the two disjoint x′ bands per column, the radial taper and whether the refinement applies,
  plus the polar-patch radii. It is the first half of `get_CSR_wake`, which now calls it. The numba
  path still evaluates each region as before and stays bit-identical (golden fixture, 208 tests,
  MPI = serial).
- **Evaluation** (`torch_backend/`): all live columns of all mesh points are packed into flat
  tensors (point, group, lo, width, s′, s′-trapezoid weight, taper). They are expanded to nodes in
  chunks of 2²¹, and the integrand is evaluated in one batched pass:
  - `interp.py` is a port of `interpolate3D_comoving_fields` (time bracket, frame blend, curvature
    shear, 4×4 B-spline taps on the two bracketing snapshots, all five fields per gather);
  - `integrand.py` ports `csr_integrand_kernel` and the geometry of `get_CSR_integrand`.

  Per-column sums go to points by `index_add`. The refinement repeats `_adapt_x_error` for all groups
  at once: each round evaluates the midpoints of the active columns, and the greedy selection runs in
  numpy, vectorised over the groups.

Selected by `CSR_computation.backend: torch` (`device`, `torch_chunk`). The MPI split works the same.
`ibp` is not ported (it is a diagnostic option and raises).

**Agreement with numba** (relative to the mesh's largest value):

| case | W | F | note |
|---|---|---|---|
| golden case, each kick on the same state | 4e-14 – 1e-13 | 5e-16 – 1e-14 | |
| golden + `near_adapt`, `near_adapt_x`, 40 x′ nodes | 1e-14 – 3e-14 | 5e-16 – 8e-15 | refinement reproduced |
| BC20 gain beam, s = 1.25 m (48 points) | 2e-13 | 2e-14 | |
| BC20 loss beam, s = 49.0 m (96 points) | 2e-15 | 5e-14 | |
| BC20 L1-17.6284 beam, s = 27.0 m (192 points) | 7e-7 | 4e-12 | 16 points |

The 7e-7 is a refinement choice. With the refinement off, the same state agrees to 6e-11, and with
one round to 3e-11. In rounds 2–4 a few columns sit at the selection threshold, and the round-off of
their error estimates flips them. The difference is bounded by `x_adapt_tol` (1e-3 of the region's
gross sum), so it is a tie, not an error.

Per point the integrand itself agrees only to ~1e-8 of its maximum, because at random source points
it is a difference of terms up to ~1e7 × larger (the ±∂ρ/∂x cancellation); the fields agree to
1e-15. The integrated wakes agree to 1e-13.

**Time on the Mac CPU (torch, 6 threads) against serial numba:**

| state | points | numba | torch layout (numpy) | torch evaluation |
|---|---|---|---|---|
| gain, 1.25 m | 48 | 1.8 s | 0.4 s | 6.5 s |
| L1-17.6284, 27.0 m | 192 | 7.9 s | 2.7 s | 22.3 s |
| loss, 49.0 m | 96 | 5.1 s | 1.1 s | 16.8 s |

The torch evaluation on CPU is 3–4× slower than numba, as expected: it is gather- and memory-bound,
and the GPU is the target. What matters is the **layout: 22–34% of numba's whole serial time**. On a
GPU with one CPU process it would run serially, against numba split over 6 ranks. A full BC20 kick
(1920 points) has ~27 s of layout against ~13 s for the whole numba kick at 6 ranks. So the layout has
to move to the device as well (P2), or be split over ranks feeding one GPU.

Tests: `test/test_torch_backend.py` (in conftest's list; skipped without torch). Whole golden runs
with both backends: every kick to 1e-8 (the kicks feed back into the beam), kernels on random
queries.

## 2. P2 (first part): the layout batched over mesh points (2026-11-27)

**Why the layout was slow.** On the L1-17.6284 state at 27.0 m, 88% of the layout time was the band
solve `_retarded_xi_bands`. It ran about 1,900 times for 192 points (~10 per point): the causal-edge
scans, the near-adapt column scans and the final bands of each region. Each call works on a few
hundred columns, so its cost was Python and numpy call overhead, not arithmetic.

**What changed.**
- The band solver now accepts one observer per column. Every operation in it is elementwise, so
  each column gets the result it would get with its observer alone.
- The layout functions that need band solves (causal edge, column scan, near-adapt nodes, far, near
  and extra regions, `wake_layout`) are generators that *yield* a `BandRequest` and receive the bands
  and branch records.
- `LayoutMixin._drive` answers the requests of one generator one by one. The plain methods use it,
  with the same calls in the same order as before.
- `_drive_many` runs the generators of many observers in lockstep and answers all pending requests
  with the same (n_iter, scale_bands) in one concatenated solve.
- The near-adapt grading recursion (two Python passes, ~300k `max` calls per 192 points) moved to a
  numba function.

**Results.** Layouts are bit-identical: every node and band edge of 192 + 96 points on two BC20
states (`array_equal`), the golden fixture, and MPI = serial.

| | layout of 192 points (L1-17.6284, 27.0 m) |
|---|---|
| per point (P1) | 3.1 s |
| batched final solve only | 1.8 s |
| batched scans + final solves | 0.76 s |
| + numba grading loop | 0.54 s, of which 0.36 s is the 14 band solves' arithmetic |

The numba path uses the batched layout too (`CSR2D._numba_wakes`, 256 points per batch), still
bit-identical. Whole wake meshes on four BC20 states, measured in one process each, are faster by:

| state | points | per-point layout | batched layout | speed-up |
|---|---|---|---|---|
| L1-17.6284, 31.3 m | 480 | 19.5 s | 14.4 s | 1.36× |
| L1-17.6284, 49.1 m | 480 | 48.0 s | 44.5 s | 1.08× |
| loss, 49.0 m | 240 | 12.0 s | 9.8 s | 1.23× |
| gain, 1.25 m | 120 | 4.4 s | 3.5 s | 1.26× |

For the torch backend the layout is now ~10% of numba's serial time, down from 22–34%. What remains
is mostly the band-solve arithmetic, which can move to the device (P2c).

## 3. P3: the differentiable run (2026-11-27)

**How it works.** `torch_backend.diff.CSR2DDiff` is CSR2D with a torch shadow of the beam. The numpy
CSR2D still makes every structural decision, on the detached values of the torch beam, and is
re-synchronised to them after every step:
- the schedule and element pieces;
- history retention and thinning;
- the deposition's fit masks;
- the wake mesh;
- the s′ layout, x′ bands and refinement choices.

The torch side recomputes every value with gradients:
- **Tracking:** bmadx on torch particles. Element parameters can be tensors (`params` =
  {(element, key): tensor}, key K1, K2, angle, E1, E2). p0c and mc2 are tensors as well, because the
  quadrupole's z correction takes `sqrt` of them.
- **Deposition:** `torch_backend.deposit.get_DF_rms`, a port of `get_DF` for the rms frame.
  - The cubic B-spline deposit is a custom autograd Function: its backward is the B-spline gather of
    the adjoint grid with B3′, and it saves only the coordinates.
  - The FFT smoothing and spectral derivatives use `torch.fft`.
  - The tilt, curvature and vx fits use the normal equations. The fit masks are detached.
- **Wake:** the P1 evaluator on a history built from the snapshot tensors (`history_from_tensors`).
  The observer vx comes from the torch interpolant.
- **Kick:** a torch port of `RegularGridInterpolator`'s bilinear lookup. Particles are mapped into
  the mesh with the detached tilt fit and ridge, evaluated at the differentiable coordinates. That
  is the consistent derivative of "kick = W at the particle", with the mesh nodes fixed in absolute
  coordinates.
- **Geometry:** with an angle parameter, the reference-orbit table and the element curvatures of
  the CSR integral are rebuilt in torch from cumulative arcs (`Orbit.from_lattice_params`). It
  agrees with `get_reference_traj` to 1e-14.

`structure=` replays a previous run's per-kick structure: the mesh, the kick-lookup frame and the
layout. With it, a finite difference sees exactly the map the gradient differentiates. Without it,
moving mesh and quadrature nodes add discretisation-level terms that the gradient, taken at fixed
structure, correctly leaves out.

**Forward.** On the golden case CSR2DDiff equals CSR2D to 4e-16 in the final beam.

**Gradients against central differences, structure replayed** (loss = 1e6·⟨pz⟩ + 1e3·σ_px of the
final beam):

| case | derivative | AD vs FD |
|---|---|---|
| golden (B1 + D1), 20k particles | random direction in all 6×20k initial coordinates | 2.4e-7 (h = 1e-6) |
| golden | bend angle (tracking only) | 1.3e-7 |
| D0, Q1, B1, S1, D1 | bend angle (tracking + CSR geometry) | 3.2e-6 (h = 1e-5·angle) |
| same | quad K1 | 6.1e-7 |
| same | sextupole K2 (a 1e-7 derivative) | 4.5e-5 (round-off limited) |

The finite differences converge to the AD values only linearly in h before round-off takes over
(coordinates: 1.8e-4 at h = 1e-4, 4.3e-5 at 1e-5, 2.4e-7 at 1e-6). The kick lookup is piecewise
bilinear, and particles cross mesh cells within ±h. The AD value is the derivative of the smooth
pieces.

**Cost** (golden, 20k particles, 8 kicks, Mac CPU): forward 17–19 s with the graph (9 s without),
backward 52–55 s. Memory was not an issue at this size. Checkpointing (plan §4) is needed for long
lattices and 1e5+ particles.

**Not yet differentiable:** windowed frames (quantile/peak: the window weights would be detached,
the rest ports as for rms), element lengths (they move the schedule), MPI.

Tests: `test/test_torch_diff.py`: deposition vs numpy plus `gradcheck`, orbit table vs numpy,
forward vs CSR2D, and one end-to-end directional derivative in (angle, K1, coordinates) against
central differences (1e-4).

## 4. Windowed frames and checkpointing (2026-11-27)

**Windowed frames (quantile, peak; BC20 needs them).** `get_DF_windowed` ports `_get_DF_quantile`.
Four things are taken from the numpy deposit of the same particles and treated as per-snapshot
structure:
- the window (lo, hi and the margins);
- the frame it implies (z̄, σ_z);
- the z smoothing width;
- the adaptive-smoothing blend weights (now kept on the tracker as `adaptive_levels`).

The window weight T(z) and everything else are differentiated. The T-weighted fits use the normal
equations with weights T, not √T rows, so the derivative stays finite where T = 0. The observer vx
blends the windowed source with the beam-wide fit as `CSR2D._observer_vx` does, with that fit
computed on the torch beam. The torch deposit matches numpy to ≤ 4e-14 for quantile, peak
(`smoothing_res_fwhm`) and adaptive smoothing.

Two things the comparison caught:
- **The kick lookup's ridge.** `CSR2D._mesh_ridge` holds w at the grid edge in windowed frames, and
  the torch kick did not. Tail particles then got a slightly different mesh row, which gave 6.6e-11
  in pz after the first kick. Fixed: the windowed forward run equals CSR2D to 4e-16.
- **Refinement ties under finite differences.** The x′ refinement chooses columns from integrand
  values. A finite-difference run moved those choices at the ties, so the error grew as h shrank
  (3.6e-3 at h = 1e-5, 1.4e-2 at 1e-6). The active columns of every round are now part of the replayed
  structure.

  | case (golden, `near_adapt` + `near_adapt_x`) | AD vs FD, random direction in all coordinates |
  |---|---|
  | quantile frame + charge mesh | 4.4e-7 (h = 1e-5), 5.4e-8 (h = 1e-6) |
  | peak frame | 4.1e-8 (h = 1e-6) |

**Checkpointing** (`CSR2DDiff(..., checkpoint=True)`). Each tracking step and each wake chunk is
recomputed in the backward pass instead of keeping its graph. A chunk keeps only its column range,
not the ~50 saved doubles per integrand node.

The first version gave a wrong gradient (dL/dangle −32.3 instead of −372.1): the recompute read the
observation time from the beam, which by then had moved on. The time is now bound to each chunk.
The gradients are then identical, and the backward pass is faster, since it no longer manipulates a
huge graph:

| golden, 20k particles, 8 kicks | forward | backward | peak RSS | dL/dangle |
|---|---|---|---|---|
| no checkpointing | 17.1 s | 55.1 s | 25.8 GB | −372.13299567 |
| checkpointing, chunk 2²¹ | 9.4 s | 20.4 s | 9.4 GB | −372.13299567 |
| checkpointing, chunk 2¹⁹ | 9.1 s | 20.2 s | 4.2 GB | same |
| checkpointing, chunk 2¹⁷ | 10.9 s | 23.0 s | 2.0 GB | same |

The forward pass alone peaks at 2.9–3.3 GB, with or without the graph. For gradient runs, use
`checkpoint=True` and `torch_chunk: 524288`.

Tests (`test_torch_diff.py`):
- windowed deposits against numpy;
- the forward run against CSR2D in the rms frame and in the quantile frame with a charge mesh;
- the end-to-end finite-difference check, now checkpointed;
- checkpointed and plain gradients equal to 1e-12.

## 5. Chicane gradient demo (2026-11-27)

`test/gpu_diff/chicane_gradients.py`: the 4-dipole benchmark chicane in a coarse setup that runs on
the Mac CPU:
- 20k particles from `chicane_init_beam.yaml`;
- 100 × 150 deposition, an 8 × 24 wake mesh, 60 x′ nodes;
- the auto schedule: 489 nodes, 105 kicks;
- numba forward: 174 s.

One angle θ drives all four bends and their rectangular edges (B1, B4: +θ; B2, B3: −θ). With the
differentiable run the CSR geometry follows θ as well. The chirp derivative (pz → pz + dh·z) comes
from the coordinate gradient, Σ_i ∂L/∂pz_i z_i, so it needs no extra run.

| quantity | value | ∂/∂θ (AD) | ∂/∂h (AD) |
|---|---|---|---|
| ⟨ΔE⟩ (CSR energy loss) | −2777.67 keV | −3.5423e6 keV/rad | 2.4448e3 keV·m |
| Δε_x (projected, dispersion removed) | 0.0525 nm | 46.030 nm/rad | −3.034e-2 nm·m |

Cost on the Mac CPU (torch, checkpointed, chunk 2¹⁹): forward 481 s, both backward passes 2858 s.

**Checks against central differences, structure replayed.** The structure now includes the
history's snapshot set per kick. Retention and drift thinning are decided on the beam, so a
replayed run must use the recorded set. A direct test showed it never differed here: at θ(1 ± 1e-4)
the replayed run's own selection equalled the record at all 105 kicks. So it is a safeguard, not
the cause of the first, poorer agreement.

| step | d⟨ΔE⟩/dθ | dΔε/dθ | d⟨ΔE⟩/dh | dΔε/dh |
|---|---|---|---|---|
| 1e-4 θ, 1e-3 σ_pz/σ_z | 6.3e-3 | 2.3e-2 | 4.1e-2 | (−0.0318 vs −0.0303) |
| 1e-5 θ, 1e-4 σ_pz/σ_z | 2.2e-5 | 1.3e-3 | 9.2e-3 | 5.3e-2 |
| 1e-6 θ, 1e-5 σ_pz/σ_z | 2.0e-4 | 2.3e-4 | 2.9e-3 | 4.4e-2 |

- **θ:** the finite differences converge onto the AD values. The error at h = 1e-4 was
  finite-difference error, not a missing term.
- **Chirp:** the finite differences of ⟨ΔE⟩ close in on the AD value. Those of Δε scatter around it
  on both sides (−0.0288, −0.0317, −0.0318 against −0.0303). That is the derivative of a 0.05 nm
  growth against a chirp that changes the compression, and at these steps it is limited by
  particles crossing kick-mesh cells. The initial emittance does not depend on the chirp
  (dε₀/dh = −4e-13).

**Bug found:** an integer element parameter (`E2: 0` in the chicane YAML) was passed to bmadx as a
Python int, and `tan()` refuses ints for torch particles. Every numeric parameter except NUM_STEPS
is now a tensor.

**GPU:** `environment-gpu.yml`, `test/gpu_diff/gpu_benchmark.py` and `gpu_benchmark.slurm` are
ready for an S3DF A100 node. Not run yet.

## 6. First GPU runs: RTX 5000 Ada workstation (2026-11-27)

**Setup.**
- Machine: Ubuntu 24.04, NVIDIA RTX 5000 Ada (32 GB), 32 CPU cores.
- Environment: Miniforge in `~/miniforge3`, env `pydfcsr-gpu` from `environment-gpu.yml` (torch 2.14.1, CUDA 13.4), repo installed editable (`pip install -e .`).
- This card's float64 is 1/64-rate: measured 0.90 TFLOP/s against 25.6 for float32 (4096² matmul).

**Tests on x86 Linux.**
- The golden fixture was made on the ARM Mac. Here it agrees to 4e-12 relative, not bit for bit: macOS libm and numba's arm64 code differ in the last bits. `test_defaults_bit_identical` is now exact on Darwin/arm64 and checks 1e-10 elsewhere.
- The whole-run torch-vs-numba test with the x′ refinement reached 4.3e-7 here: round-off decides the threshold ties, bounded by `x_adapt_tol`. Its tolerance is now 1e-5 for the refinement case and still 1e-8 without it.
- All other tests pass, and the new CUDA tests (plain and compiled) agree with numba to 1e-8.

**Why the plain GPU evaluation was only 4× one CPU core.** Scaling the chicane wake mesh from 6M to
113M integrand nodes left the GPU evaluation at a constant 4.3× serial numba, about 23M nodes/s. So it
is not launch overhead, and not float64 arithmetic either: about 800 operations per node is only
~20 GFLOP/s. Each of the ~300 elementwise torch operations per node writes a chunk-sized array, and
the 160-tap B-spline gather reads scattered addresses: the evaluation is bound by memory traffic.

`CSR_computation.torch_compile: true` fuses the integrand (history interpolation and kernel) with
`torch.compile`, and this gave 10×. Notes:
- a data-dependent branch in `Orbit.vectors` (`if before.any()`) broke the graph; it is now an
  unconditional `torch.where`;
- triton needs a C compiler and the CUDA headers (`c-compiler`, `cuda-driver-dev`,
  `cuda-cudart-dev`, now in `environment-gpu.yml`; `export CC=$CONDA_PREFIX/bin/gcc`);
- the first calls in a process compile (25–110 s, cached on disk afterwards).

**Benchmark** (`test/gpu_diff/gpu_benchmark.py`; chicane wake mesh in B2, 20k particles, 192 points,
106k columns; golden differentiable run, 20k particles, 8 kicks, checkpointed):

| | numba (1 core) | torch CPU (16 threads) | CUDA | CUDA compiled |
|---|---|---|---|---|
| wake mesh, total | 1.8 s | 8.05 s | 0.60 s | **0.28 s** |
| … of which evaluation | ~1.6 s | 7.8 s | 0.4 s | 0.04 s (40× one core) |
| … of which layout (numpy, CPU) | | 0.2 s | 0.2 s | 0.2 s |
| agreement with numba | | 9.6e-11 | 5.5e-10 | 7.2e-10 |
| differentiable golden: forward / backward | — | 6.5 / 20.4 s | 2.1 / 16.6 s | **1.8 / 2.8 s** |
| gradient vs CPU | | | 9e-11 | 9e-11 (dL/dangle), 6e-10 (coordinates) |

Larger meshes, plain CUDA (12×40 points with 100 x′ nodes: 26M nodes; 16×64 with 200: 113M): 4.3×
one numba core in the evaluation at every size. Compiled, on the 12×40 mesh: evaluation 1.30 → 0.13 s.

**Where it stands.**
- Gradients: a differentiable run on this GPU is 7× faster than torch on the CPU in the backward
  pass, 2.8 s against 20.4 s on the golden case. That is the case the GPU is for.
- Forward-only wakes: the compiled evaluation (40× one core) is no longer the cost; the numpy layout
  on the CPU is (0.2 of 0.28 s). numba with ~16 MPI ranks on this 32-core machine (~0.11 s,
  extrapolated linearly) is still faster than one GPU process. Next: the band solve, which is most of
  the layout, in torch on the device (P2c), or the layout split over CPU processes feeding the GPU.

## 7. The chicane gradient demo on the GPU (2026-11-27)

`chicane_gradients.py grad 20000 --device cuda --compile` on the RTX 5000 Ada (the coarse chicane of
§5: 20k particles, 489 steps, 105 kicks):

| | Mac CPU (torch, 6 threads) | RTX 5000 Ada, compiled |
|---|---|---|
| forward, differentiable | 481 s | **99 s** |
| both backward passes (⟨ΔE⟩ and Δε) | 2858 s | **227 s** (including the first-run compiling) |
| 4 finite-difference forward runs | ~40 min (2 in parallel) | ~7 min |
| whole job | ~2 h | 12.2 min |

For comparison, the serial numba forward run (no gradients) takes 236 s on this machine and 174 s on
the Mac. So one differentiable GPU forward run is 2.4× faster than a plain numba run on one core
here, and it gives the gradients.

**Results** agree with the Mac's.

| quantity | GPU | Mac (§5) |
|---|---|---|
| ⟨ΔE⟩ | −2777.05 keV | −2777.67 keV |
| d⟨ΔE⟩/dθ | −3.54216e6 keV/rad | −3.54234e6 |
| d⟨ΔE⟩/dh | 2.44476e3 keV·m | 2.44479e3 |
| dΔε/dθ | 46.037 nm/rad | 46.030 |
| dΔε/dh | −3.0348e-2 nm·m | −3.0336e-2 |

The beam itself differs slightly between the machines: distgen draws the same 20k particles to
different last bits on ARM and x86, and the initial ⟨pz⟩·E0 here is −0.026 keV.

Finite differences at the same steps as on the Mac give the same agreement: d⟨ΔE⟩/dθ 1.9e-5,
dΔε/dθ 1.3e-3, d⟨ΔE⟩/dh 9.2e-3, dΔε/dh 5.3e-2.

**GPU against numba over the whole chicane.** numba gives ⟨ΔE⟩ = −2776.91 keV here, 5e-5 below the
GPU's −2777.05 keV. Each kick's wake agrees to ~1e-9 (§6). Over 105 kicks the two runs see
round-off-different beams, and the history's drift thinning (tolerance 1%) and retention are
thresholds that can flip on round-off. Not verified; on the Mac the CPU torch run was 1e-5 from
numba.

**Fix.** A compiled backward pass reuses ("donates") its buffers, so it allows only one backward per
forward. The demo takes two gradients from one forward (`retain_graph=True`), which failed. With
`torch_compile` the evaluator now sets `torch._functorch.config.donated_buffer = False`.

## 8. Parameterised initial beams (2026-11-27)

**Why.** A gradient with respect to single particles is not useful:
- 6N unknowns;
- each particle moves the collective field by O(1/N);
- the derivative is only piecewise smooth, because the kick lookup is bilinear and the structure is
  held fixed.

The useful gradient is with respect to parameters p of the beam's **distribution**: current profile,
chirp, emittance. `torch_backend/beam_param.py` keeps the randomness fixed (a given beam, or draws
made once) and builds the particles as a differentiable function x_i = g(ξ_i; p). The loss is then a
smooth, deterministic function of p, and dL/dp = Σ_i ∂L/∂x_i ∂x_i/∂p averages over all particles.
The per-particle gradient remains only the inner link of the chain rule.

| class | what it is | parameters |
|---|---|---|
| `BeamTransform` (a) | a fixed beam (file, distgen, upstream code) with physical knobs; identity at the defaults | `z_shift`, `z_scale`, `profile_knots` (a monotonic map φ of z: φ(w) = −W + 2W·C(w)/C(W), C = ∫exp(q), q piecewise linear in 9 knots on ±4σ_z, so horns move, grow or shrink while every correlation of the beam is kept), `espread_scale` (about the beam's linear pz(z)), `chirp`, `chirp2` |
| `BeamFromParams` (b) | a beam from physical parameters on seeded fixed draws | Twiss and geometric emittance in x and y; profile `gaussian` (σ_z) or `spline` (log-current knots, sampled by inverse CDF, starting from the Gaussian); `chirp`, `chirp2`, `sigma_pz`, `pz_mean` |
| `NeuralBeam` (c) | particles = mean + scale·(ξ + MLP(ξ)), with fixed 6D normal draws ξ | the MLP weights (last layer zero-initialised: the start is the uncorrelated Gaussian of the given rms sizes) |

Usage:
```python
t = BeamTransform(input_coords)                  # (6, N) of the fixed beam
d = CSR2DDiff(input_file=cfg, coords=t.beam(), checkpoint=True); d.run()
loss(d.tp).backward()                            # -> t.params['chirp'].grad, ['profile_knots'].grad ...
```
`t.beam(p={...})` overrides knobs, for finite differences or line searches. The structure
(schedule, windows, mesh, layout) is decided from the beam the run sees. When an optimisation moves
the beam far, rerun without `structure=` to rebuild it.

**Tests** (`test/test_beam_param.py`):
- **identity:** `BeamTransform` returns the input beam to round-off;
- **knobs:** `z_scale` and `chirp` act exactly, and the profile map is monotonic (it keeps the
  particles' order);
- **statistics:** `BeamFromParams` reproduces ε, β, α, σ_z and the chirp to ≤ 2% on 2e5 particles;
- **`gradcheck`** of all three generators;
- **end to end:** the gradient of the golden run's CSR loss with respect to a direction in (chirp,
  z_scale, one profile knot), through `CSR2DDiff`, agrees with central differences to 1e-4
  (structure replayed).

Full suite: 223 passed.

**Fix:** a local `import torch._functorch.config` inside `TorchWake.__init__` made `torch` a local
name for the whole function, so the uncompiled path raised UnboundLocalError. It now imports
`from torch._functorch import config`.

## 9. P2c: the band solve on the GPU (2026-11-28)

**Why.** With the compiled evaluation the CPU-side layout was most of a wake mesh's time: 3.09 of
3.59 s on a 1920-point mesh. Two thirds of the layout is the band solve: the fixed point through the
retarded frame, Eq. 4.24 and the band widths. It is elementwise arithmetic over all columns of all
observers, batched since P2a into a few calls per mesh, so it suits the GPU.

**How.** `torch_backend/bands_t.BandSolver` ports `_retarded_xi_bands` line by line, with
`_comoving_frame_at` (and its one-snapshot history case), `_eq424` and `_curv_shift_at`. It uses
the lattice file's geometry, like the numpy layout. `LayoutMixin._drive_many` calls it when
`sim._band_solver` is set. `TorchWake` sets that only inside its own layout pass, when
`CSR_computation.torch_bands: true`, so the numba path is untouched. The rest of the layout (node
construction, the scans' density lookups) stays numpy.

**Same layouts.** Node counts are identical at every point; nodes and band edges agree to round-off:

| state | points | node counts identical | max rel diff | numpy layout | GPU bands |
|---|---|---|---|---|---|
| chicane B2, 8×24 | 192 | 192/192 | 5.9e-12 | 0.23 s | 0.08 s |
| chicane B2, 12×160 | 1920 | 1920/1920 | 1.4e-11 | 2.57 s | **0.29 s** (8.8×) |
| golden, quantile frame + `near_adapt` + x′ refinement, 12×160 | 1920 | 1920/1920 | 1.6e-13 | 5.07 s | 1.58 s (3.2×) |

With `near_adapt`, what remains is Python that runs once per point: the near-adapt node construction
(1.2 s of 1.58) and the per-request bookkeeping of the batched driver. Vectorising the near-adapt
construction over points would be the next step there.

**Whole wake mesh** (chicane B2, 12×160 = 1920 points, 100 x′ nodes):

| | time | vs one numba core | vs numba |
|---|---|---|---|
| numba, 1 core | 23.4 s | 1× | |
| GPU, compiled, numpy bands | 3.59 s (layout 3.09, eval 0.50) | 7× | 7.8e-10 |
| GPU, compiled, GPU bands | **1.05 s** (layout 0.56, eval 0.49) | **22×** | 2.1e-9 |

Test: `test_torch_backend.py::test_torch_band_solver_reproduces_the_layout` (CPU device, quantile
frame with `near_adapt` + x′ refinement: same node counts, nodes and edges to 1e-10).

## 10. Segment checkpointing (2026-11-28)

**Why.** Reverse mode needs every step's beam in the backward pass, because the tracking maps, the
deposit and the kick lookup are nonlinear in it. Checkpointing every step kept 6N doubles per step:
about 85 GB for BC20 (1771 steps, 1e6 particles), 23 GB for the chicane (489 steps). That holds
whether the inputs are particles or beam parameters.

**How.**
- **Pure operations on a tape.** The torch side of each step is now a pure operation that reads no
  mutable run state: `op_track(beam, element, ele, params)`, `op_snap(beam, window structure)` and
  `op_kick(beam, snapshots, kick record, L_kick, params)`. The wake evaluator takes the observation
  time as an argument for the same reason.
- **Forward pass** (`CSR2DDiff(segment=k)`): runs without a graph. It records these operations on a
  tape and keeps only the beam every k tracking steps plus every snapshot (fields and frame).
- **Reverse sweep** (`segment_gradient(loss_fn, coords=)`): from the end, each segment is recomputed
  with gradients from its stored start beam. Three adjoints are carried backwards: the beam's, the
  snapshots' (a kick reads snapshots made in earlier segments, so their gradients from later
  segments are added up and passed on), and the parameters'. These finally go through the
  parameters' own graphs (a bend's −θ, a `BeamTransform`) by `autograd.backward`.
- With `checkpoint=True` the segment's own steps, wake chunks and (new) deposits are checkpointed
  as well. Without the deposit checkpoint each snapshot's fits kept dozens of particle-sized
  intermediates.

**Same gradient.** On the golden case, gradients with respect to the bend angle and the
`BeamTransform` knobs (chirp, z_scale, 9 profile knots) agree with the per-step checkpointed backward
pass to 5e-13 for k = 3 and k = 1000, and the loss to 1.6e-13. A test now covers this, including a
derived parameter (2θ − θ₀) whose gradient must reach the leaf. The first 1e6 run lost its θ
gradient on exactly that: the sweep assigned gradients to the derived ±θ tensors directly instead
of passing them through `backward`.

**1e6 particles on the chicane** (`test/gpu_diff/chicane_segment.py`; RTX 5000 Ada, compiled, GPU
bands; k = 22, 24 stored beams, 105 kicks):

| | peak GPU memory | forward (no graph) | segmented gradient |
|---|---|---|---|
| deposit not checkpointed | 17.6 GB | 314 s | 184 s |
| deposit checkpointed | **9.8 GB** | 315 s | 192 s |
| checkpoint every step (estimate) | > 23 GB for the beams alone | | |

| quantity | 1e6 particles | 20k particles |
|---|---|---|
| ⟨ΔE⟩ | −2814.6 keV | −2777 |
| d⟨ΔE⟩/dθ | −3.5262e6 keV/rad | −3.542e6 |
| d⟨ΔE⟩/d chirp | 2433.5 keV·m | 2444.8 |
| d⟨ΔE⟩/d z_scale | 9.034e4 keV | |

d⟨ΔE⟩/d(profile knot) at w = −4 … +4:

| w | −4 | −3 | −2 | −1 | 0 | +1 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|---|---|
| keV per unit | −4.9e3 | −9.8e3 | −7.2e3 | +9.2e3 | +3.4e4 | +8.4e3 | −1.0e4 | −1.3e4 | −6.3e3 |

Physically: stretching the core (positive knot near w = 0) lowers the peak current and reduces the
loss; stretching the tails compresses the core relative to them, which increases it. The gradient
pass is faster than the forward pass because the forward pass also runs the numpy structure (the
1e6-particle numba deposit and the layout on the CPU).

**Open: GPU runs are not bit-reproducible.** Two forward runs of the identical 1e6 beam (identical
Hammersley-sampled distgen output, checked) gave ⟨ΔE⟩ −2815.86 and −2814.64 keV (4e-4); the
gradients differ by 3e-5. The likely cause is CUDA's `index_add` (atomic adds in varying order),
with the round-off flipping structural thresholds (drift thinning, node counts) over the 105 kicks.
Not verified; `torch.use_deterministic_algorithms(True)` would test it.

BC20 projection (1771 steps, k ≈ 42): ~42 stored beams (2 GB) plus one 42-step segment, so roughly
10–14 GB. It fits the 32 GB card.

## 11. The near-adapt node construction batched over mesh points (2026-11-28)

**Why.** With the band solve on the GPU (§9), a 1920-point `near_adapt` layout still took 1.44 s.
1.1 s of that was `_g_near_adapt_nodes`, which runs per point: the bisection rounds of the column
scan (each a few dozen small numpy calls on a few hundred values), one density lookup per request,
and the final monitor, grading and inverse CDF. That is 10,180 generator resumptions per layout.

**How.**
- **A new request type.** With the batched construction available, a point's near region yields one
  `NearAdaptRequest` (layout.py) instead of running its own rounds. `_drive` answers it with the
  per-point generator, so the numba path is unchanged. `_drive_many` answers all points' requests
  at once with `sim._near_adapt_batch`, set by the torch evaluator together with the GPU band solver
  (`torch_bands`).
- **`torch_backend/near_adapt_t.near_adapt_batch`** runs each bisection round for all points together.
  The intervals live on flat arrays with a segment id per point. Each round needs one band solve
  (GPU) and one density lookup. The merge sorts by (segment, s′) and drops duplicates, keeping the
  old point as `np.unique` does.
- **The final steps** go through one numba kernel over all segments: np.gradient's formula, the
  grading recursion, the cumulative integral and the inverse CDF.
- **Also on the numba path:** the interval splitting inside the per-point rounds is now one
  vectorised expression instead of a Python loop over intervals. It is bit-identical (same
  operation order) and the per-point numpy layout went 5.34 → 5.11 s.

**Results** (golden case, quantile frame + `near_adapt` + x′ refinement, 12×160 = 1920 points):

| layout | time | node counts identical | max rel diff |
|---|---|---|---|
| numpy (the numba path) | 5.11 s | (reference) | |
| GPU bands, per-point near-adapt | 1.48 s | 1920/1920 | 1.6e-13 |
| GPU bands, batched near-adapt | **0.87 s** | 1920/1920 | 1.6e-13 |

- The numba path's layouts are bit-identical to before (`array_equal` on all 1920), and MPI equals
  serial.
- What remains is spread thinly over the per-point generator steps (far and base near nodes, extra
  regions) and the GPU→CPU copies of the band results, with no single hot spot left.

A BC20-type `near_adapt` kick on this GPU is now about 0.9 s of layout plus ~0.5 s of compiled
evaluation, against ~5 s of layout alone before §9. Test: the layout test of §9 now also runs the
batched near-adapt. Full suite: 225 passed.

## 12. The full BC20 run on the GPU (2026-11-28)

Indranil's L1-17.6284 beam with the recommended recipe (`run_indranil.py b176_v2`):
- 1e6 particles, 1771 steps, 315 kicks;
- a 12×160 charge mesh, `frame: auto` (it chose quantile, as on the Mac);
- `near_adapt` + x′ refinement, 100 x′ nodes, prehistory 45 m.

It ran with `backend: torch`, `device: cuda`, `torch_compile`, `torch_bands`
(`test/gpu_diff/run_bc20_gpu.py`, output in `benchmark_results/bc20_indranil/runs_gpu/`).

| | RTX 5000 Ada, 1 process | Mac, numba, 6 MPI ranks (`b176_err_fl1`) |
|---|---|---|
| run time | **44.2 min** (315 kicks: 1843 s, 5.8 s each; 1456 other steps: 804 s, 0.55 s each) | 2.6 h |
| total energy loss vs CSR off | **−23.838 MeV** | −23.834 MeV |

The CSR-off reference (`b176_off`, 4.6 min on the CPU) was rerun here. The two runs agree to
1.7e-4, the level of the GPU's run-to-run reproducibility (§10) and of the x′-refinement ties. 1D
gives −28.58 MeV.

The ~0.55 s per non-kick step is the 1e6-particle deposit and tracking, still numba and numpy on
the CPU in the plain torch-backend run. It is now 30% of the run, and moving it to the GPU (the
torch deposit of `CSR2DDiff` already exists) is the next speed-up.

## 13. The 1D model differentiable (2026-11-28)

`torch_backend/csr1d_diff.CSR1DDiff` is `csr1d.CSR1D` with a torch shadow of the beam, as
`CSR2DDiff` is for 2D. The numpy CSR1D decides the structure on the detached beam: the schedule, the
bin grid of each kick (its exact edges are recorded), the geometry case and the kick lengths. The
torch side recomputes the values:

- **line density:** a deposit on the kick's bins, the Savitzky–Golay filter as a fixed convolution
  (scipy's coefficients, zero padding as `mode='constant'`), the clip at 0 and the renormalisation,
  and λ′ as np.gradient;
- **wakes:** cases A/B and C/D of `csr1d.py` in torch.
  - The product-integration weights of the u^(−1/3) integral are exact for piecewise-linear λ′, and
    so differentiable in U = Rφ³/24; the cell count is structure.
  - Case D's Gauss–Legendre weights use ψ(u) from a detached bisection plus one Newton step at the
    root. That step leaves the value unchanged and gives the implicit-function derivative in R, x_R
    and u.
  - The shifted λ terms are linear interpolations.
- **geometry:** with a bend-angle parameter, R = L/|θ|, φ (the same fraction of the bend), φm and x_R
  (the same distance past its exit).
- **kick:** pz += L_kick·W(z)/E0 by linear interpolation of W.

The tracking, element and segment machinery is `CSR2DDiff`'s, borrowed as `CSR1D` borrows `CSR2D`'s
methods. The lattice tensors are now `lattice_params` in both drivers, because `CSR1D.params` is its
`CSR_1D` block.

**Two deliberate differences from CSR1D:**
- **Deposit `cic`** (default, linear weights on the bins). CSR1D's histogram has zero derivative with
  respect to the particle positions, so a chirp or a bunch-length change could not reach the wake
  through it. `deposit='histogram'` reproduces CSR1D for checks.
- **Linear kick interpolation** (`CSR_1D.kick_interp: linear`). A differentiable not-a-knot spline
  would need a banded solve per kick.

**Checks** (golden lattice, 20k particles):
- **Wakes vs CSR1D**, histogram deposit, linear kicks: 7 of 8 kicks agree to ≤ 5e-13. At kick 4 a
  particle at a bin edge falls into the other bin (torch and numpy tracking differ at 1e-16), and
  the wake moves 1.6e-3. That is the histogram's discontinuity, and why it cannot carry gradients.
  Rebuilding the edges from the bin centres had moved four particles at edges (5e-4 in pz); the
  kick record therefore keeps the exact edges.
- **Gradients vs central differences**, structure replayed:

  | derivative | rel |
  |---|---|
  | bend angle | 1.6e-7 |
  | chirp | 9.3e-8 |
  | z_scale | 2.1e-5 |
  | one profile knot | 1.5e-5 |

  The cic deposit is piecewise linear in z, so the finite differences converge only linearly.
- **Segmented gradient** = plain backward to 1e-16.
- **Cost:** the golden gradient run takes 1.1 s.

**The chicane in 1D** (`test/gpu_diff/chicane_gradients_1d.py`; the coarse 20k chicane of §5, θ on all
four bends; forward 4 s, backward 2 s on the CPU):

| | 1D (bins: extent 300) | 1D (peak, 20/FWHM) | 2D (§5) |
|---|---|---|---|
| ⟨ΔE⟩ | −1745 keV | −1740 | −2777 |
| d⟨ΔE⟩/dθ | −7.862e5 keV/rad | −7.825e5 | −3.542e6 |
| d⟨ΔE⟩/dh | 516.6 keV·m | 514.3 | 2444.8 |

The 1D gradients agree with central differences (θ 5e-5 and chirp 1.5e-5 at h = 1e-6). So the 4.5×
gap is between the models, not a numerical one, and the bin resolution does not change it. On this
chicane 2D loses 4× more energy than 1D in B3–D3, where the compressed bunch is strongly tilted
(§9 of DFCSR_2D_methods), and θ and the chirp set exactly that tilt. Open: a per-element breakdown
of the gradient would show where the two models' sensitivities part.

Tests: `test_torch_diff.py::test_csr1d_diff_wakes_match_csr1d`, `::test_csr1d_diff_gradients`.

## 14. Profiling BC20 on the GPU, and the deposit on the device (2026-11-30)

**Profile** (`test/gpu_diff/profile_bc20.py`): timing wrappers around every stage, with the GPU
synchronised at each boundary; Indranil's `b176_v2` on the GPU settings of §12, the first 20 m
(118 kicks, 1066 s).

| stage | total | per kick or snapshot |
|---|---|---|
| kicks | 608 s (57%) | 5.15 s |
| … x′ refinement rounds (GPU) | 222 s | 1.88 s |
| … layout | 151 s | 1.28 s (near-adapt batch 0.62, GPU band solves 0.20) |
| … base evaluation pass | 59 s | 0.50 s |
| … wake-mesh construction (numpy, all particles) | 40 s | 0.34 s |
| … kick application (scipy, all particles) | 27 s | 0.23 s |
| … polar patch | 17 s | 0.14 s |
| snapshot deposits (`get_DF`, numpy/numba, 1e6 particles) | 350 s (33%) | 0.51 s |
| tracking | 87 s (8%) | 0.035 s per step |

**The deposit.** One `get_DF` of the 1e6-particle BC20 beam costs 0.555 s. Its two B-spline
deposits are only 0.063 s of that; the rest is numpy passes over the particle arrays: masks, window
weights, the curvature shift, column stacks, lstsq, quantiles.

**On the device.** `CSR_computation.torch_deposit: true` (`torch_backend/deposit_device.py`) keeps
the structural decisions in numpy, with the same code as `get_DF`: the quantile window, the peak
window and its rate limiter, the smoothing cap, and the adaptive-smoothing weights. The adaptive
weights are computed from the device's raw deposited density through a callback. The deposit, the
fits, the smoothing and the derivatives are `get_DF_rms` / `get_DF_windowed` in torch. The results
go into the tracker as `get_DF` would write them: fields, frame, window, f_window, res_z, and the
clip and edge checks. `CSR2D._deposit` picks the path for both the initial and every later
snapshot.

| frame | numpy | GPU | fields | frame scalars |
|---|---|---|---|---|
| quantile | 0.563 s | **0.094 s** | ≤ 4e-12 | ≤ 1e-13, window identical |
| peak | 0.529 s | 0.155 s | ≤ 1e-13 | ≤ 5e-14 |
| rms | 0.476 s | 0.037 s | ≤ 1e-11 | ≤ 1e-10 |

The first 20 m of BC20 take **739 s instead of 1066 s**: snapshots 350 → 50 s. Kicks are now 79% of
the run, and the next items there are:
- the CPU work on all particles per kick: mesh construction 0.34 s, kick application 0.23 s,
  diagnostics ~0.65 s;
- then the x′ refinement (1.8 s).

Test: `test_torch_backend.py::test_device_deposit_matches_numpy` (rms, quantile with adaptive
smoothing, peak with the FWHM cap; CPU device). Full suite: 230 passed.

## 15. Per-kick CPU work on the particles (2026-11-30)

After §14, ~0.83 s per BC20 kick was CPU work on all 1e6 particles: wake-mesh construction 0.34 s,
kick application 0.29 s, the windowed-frame diagnostics 0.20 s. It was mostly numpy passes, some of
them repeated.

**Bit-identical fixes (numba path too):**
- **The beam's tilt fit (`slope`) and `x_transform` are cached per particle set** (`Beam._cached`,
  keyed on the `Particle` object, which tracking and kicks replace). Before, one `update_status`
  ran the all-particle `polyfit` twice (for `slope` and inside `sigma_x_transform`), and the mesh,
  the vx fit and the kick lookup each ran it again.
- **The ridge offset σξ·g(w) is cached** per (particle set, snapshot). The mesh and the kick lookup
  each computed it (60 ms each).
- **Proof:** the golden runs, rms and quantile/charge-mesh/`near_adapt`, are bit-identical to the
  previous commit (all 72 arrays, `array_equal`, compared through a temporary worktree of HEAD),
  and MPI equals serial.

**Torch backend only (equal to round-off):**
- the kick lookup (`Beam.apply_wakes(device=)`, the bilinear lookup of the differentiable run
  instead of scipy's `RegularGridInterpolator`, whose index search was 0.11 s);
- the beam-wide vx fit of the observer velocity (normal equations on the device);
- the diagnostics' interpolation of the 1D wakes to every particle
  (`dropped_wake_fraction(device=)`).

**Result** (first 20 m of BC20):

| | before | after |
|---|---|---|
| mesh construction | 0.34 s | 0.15 s per kick |
| kick application | 0.23 s | 0.045 s per kick |
| tracking (`update_status`) | 0.035 s | 0.028 s per step |
| **run** | 739 s | **672 s** (1066 s before §14) |

The kicks' remaining CPU overhead is ~0.6 s per kick, mostly the diagnostics and Python. The wake
evaluation is now 3.7 of the 4.5 s per kick, and its largest part is the x′ refinement rounds
(1.8 s).

## 16. Bit-reproducible GPU runs (2026-11-30)

**The problem.** Two identical 1e6-particle BC20 runs gave ⟨ΔE⟩ −2815.86 and −2814.64 keV (§10). On
the golden case (torch backend, device deposit, GPU bands, quantile frame, `near_adapt` + x′
refinement) the same happens on a small scale:
- two runs already differ at round-off from the first kick (7e-15 in dE_0);
- at kick 4 the difference jumps to 6e-6 of the wake, where the round-off flips a discrete choice
  (an x′-refinement selection; history thinning is the other candidate).

**The cause.** CUDA's scatter operations (`index_add` and the like, in the deposit and in the
evaluator's sums to points) use atomic additions, whose order changes from run to run.

**The fix.** `torch.use_deterministic_algorithms(True)` switches them to order-fixed
implementations. Every operation the backend uses has one, so none raised an error. With it, two
golden runs are bit-identical (0 of 36 arrays differ), with or without `torch_compile`.
- `CSR_computation.torch_deterministic` is on by default. `CSR2D.parse_input` applies it for the
  torch backend; `CSR2DDiff` and `CSR1DDiff` apply it before their first deposit.
- `torch_backend/__init__.py` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (deterministic cuBLAS for the
  fits' matrix products) when the backend is imported, before CUDA initialises cuBLAS.

**Results:**
- **BC20, 1e6 particles:** two runs to s = 3 m have bit-identical final beams (max |diff| 0).
- **Cost:** golden 12×160 mesh compiled, 17.5 → 19.2 s (+10%); BC20 first 20 m, 672 → 702 s (+4.5%;
  kicks 4.51 → 4.70 s, snapshots 0.020 → 0.023 s).

Test: `test_torch_backend.py::test_cuda_runs_are_bit_reproducible` (skipped without CUDA).

Note: runs on different GPUs, or with different torch/CUDA versions, can still differ at round-off;
deterministic means the same machine and software give the same bits.

## 17. Physics check of the gradients: steady-state CSR in one dipole (2026-11-30)

**Why.** The finite-difference checks of §5–13 only show that the gradient is the derivative of the
code's own forward map. They say nothing about whether that map has the right physics dependence.
Here the reference is not the code: for a Gaussian bunch in steady state the 1D CSR wake is

    <W> = -0.3505 N r_e mc^2 / (R^(2/3) sigma_z^(4/3))

(the script integrates the Derbenev/Saldin formula and gets 0.35047), so at the exit of a long bend
of fixed length L (R = L/theta) the logarithmic derivatives are exact numbers:
d ln<W>/d ln sigma_z = -4/3, d ln<W>/d ln theta = +2/3, and d ln<W>/d ln sigma_x = 0 for a beam much
thinner than sigma_z (R/sigma_z)^(1/3).

**Setup** (`test/gpu_diff/dipole_physics.py`). A 0.2 m drift and one sector dipole, R = 10 m, L = 2 m =
4.1 L_f, 2 m of prehistory. Gaussian beam from `BeamFromParams`: sigma_z = 50 um, eps_x = 1 pm with
beta_x setting sigma_x, sigma_pz = 1e-5, 0.1 nC at 5 GeV. At this charge the beam does not change
in the bend: R56 sigma_delta and R51 x, R52 x' move z by well under 1% of sigma_z. Observables: <W>_exit
(the last kick's wake mesh averaged over the particles, MeV/m), and the total <dE>, which also
contains the entrance transient and has no closed form here. Each slope is computed three ways:
autodiff (structure frozen at the nominal run); central differences at +-1e-4 with the structure
replayed (the same derivative AD computes); and a scan of independent runs at +-5%, each deciding
its own frames, layout and refinement (the derivative of what the production code computes).

**First result: the 2D code underestimates the wake of a very thin beam.** The coarse smoke test
(sigma_x = 3.2 um) gave 2D slopes 5–13% off and <W> 0.89x the analytic value, while 1D was at
0.3–0.7%. Forward only, 200k particles (`--conv`):

| 2D, sigma_x = 3.2 um       | coarse | mid    | fine   |
|----------------------------|--------|--------|--------|
| <W>_exit / analytic        | 0.905  | 0.920  | 0.925  |

The deposit's z smoothing (3 bins = 0.2 / 0.1 / 0.05 sigma_z) widens the bunch and lowers W by
2.6 / 0.7 / 0.2%. With that taken out the ratio is 0.93 at every resolution, so the gap is not
resolution. Nor is it reach: n_formation_length 1, 2, 4 at mid gives 0.9198, 0.9203, 0.9203. It
depends on the beam width, which physically it should not, even 100x inside the thin limit (2.9 mm):

| sigma_x [um] (mid, 200k)   | 1     | 3.2   | 10    | 30    |
|----------------------------|-------|-------|-------|-------|
| <W>_exit / analytic        | 0.825 | 0.920 | 0.989 | 0.985 |

![dipole physics](../pyDFCSR_2D/test/benchmark_results/gpu_diff/dipole_physics.png)

From 10 um up, 2D agrees with the steady state to about 1%, half of which is the smoothing bias.
Below that the wake falls away: at sigma_x/sigma_z = 0.02 it is 18% low. 1D is unaffected (0.9998).
**Resolved in §20: physics, not numerics.** These thin beams expand (betatron divergence at small β,
and dispersion acting on the energy spread), and the ρ·div v term of the expanding beam reduces the
loss. With a parallel beam and no energy spread the 2D wake matches to 0.2% down to σx = 0.32 µm.

**The gradient check, sigma_x = 10 um, mid preset, 50k particles** (200k ran out of the 32 GB in
the backward pass). 2D forward: <W>_exit = 0.987x analytic, 1D 0.996x.

| d ln O / d ln p     | 2D AD    | 2D FD replayed | 2D scan  | 1D AD    | 1D scan  | analytic |
|---------------------|----------|----------------|----------|----------|----------|----------|
| <W>_exit, sigma_z   | -1.34051 | -1.34051       | -1.33337 | -1.32315 | -1.33244 | -1.33333 |
| <W>_exit, theta     | +0.67285 | +0.67285       | +0.67686 | +0.66642 | +0.66607 | +0.66667 |
| <W>_exit, sigma_x^2 | +0.00823 | +0.00823       | +0.00833 | -0.00111 | -0.00146 | 0        |
| <dE>, sigma_z       | -1.41597 | -1.41597       | -1.40941 | -1.38170 | -1.39022 |          |
| <dE>, theta         | +0.84451 | +0.84451       | +0.85051 | +0.77652 | +0.77983 |          |
| <dE>, sigma_x^2     | +0.00225 | +0.00225       | +0.00221 | -0.00044 | -0.00072 |          |

- **Autodiff = replayed FD to all printed digits**, as before: the backward pass is right.
- **The frozen-structure gradient agrees with the scan of independent runs to 0.5–0.7%** (σz, θ),
  in 2D and in 1D. The terms the frozen structure leaves out (frames, layout, refinement and bins
  that move with the parameters) are below 1% here.
- **Both agree with the analytic steady state:** 2D 0.5% (σz) and 0.9% (θ), 1D 0.8% and 0.04%. The
  σx dependence is 0.008 in 2D (d ln W/d ln σx = 0.016), i.e. W changes 0.16% for a 10% wider beam;
  the analytic value is 0.
- The total <dE> slopes are steeper than -4/3 and +2/3 because of the entrance transient. 2D and 1D
  differ there by 2.5% (σz) and 9% (θ), the 2D-vs-1D transient difference.
- In the 3.2 um smoke test the 2D AD and scan slopes for θ differed by 13%; that was the thin-beam
  deficit above, which varies with the parameters, not a gradient error.

Cost: the 2D backward pass took 895 s against a 30 s forward pass (30x, and 26x in the coarse 20k
smoke test, two backward passes for the two observables). This ratio is much larger than the
chicane's (§9: 0.6x). Not yet profiled.

Next: the thin-beam chicane, to see whether the 4.5x difference between the 1D and 2D chicane
θ-gradients (§13) is physics.

## 18. The slow backward pass: gathers from tables with few distinct rows (2026-11-30)

**Symptom.** In the dipole check (§17) the 2D backward pass took 26–30× the forward pass, against
0.6× on the chicane in §10. With one observable on the coarse 20k dipole: forward 8.6 s, backward
132.8 s (15×).

**Not deterministic mode.** The first suspect was `torch_deterministic` (§16), which was switched on
between the two measurements. With it off, the backward pass took 128.6 s, and the gradients were
the same to all printed digits.

**The profile** (`test/gpu_diff/profile_backward.py --prof`): 93% of the backward pass's CUDA time
(120 of 128 s) was one operator, `aten::_index_put_impl_` → `indexing_backward_kernel`. That is the
backward pass of a gather `table[idx]`: an accumulating scatter. PyTorch's CUDA kernel for it sorts
the indices and sums each run of equal indices serially, in deterministic mode or not. A
microbenchmark (2M indices) shows the cost depends on the duplication: a 75 000-row table costs
0.7 ms, a 20-row table 8 ms (17 ms with 2 columns), a 2-row table 65 ms (195 ms with 2 columns).

Grouped by input shape, the slow calls were:

| table | calls | time | why its rows are few |
|---|---|---|---|
| orbit table (2040 × 6) | 424 | 19.2 s (45–74 ms per call) | one chunk's nodes lie in a narrow s′ range, so they read a few dozen of the 2040 rows |
| history frame quantities (29–50 snapshots; z_bar, σ_ξ, σ_z, poly, curvature, at k and k+1) | 96 per table | 3.2 s per table (34 ms per call) | every node reads one of a few dozen snapshots |
| element curvatures (2 elements) | | (part of the first profile's 96 s) | 2 rows |

**Fix** (`torch_backend/gather.py`, `take(table, idx)`). A gather whose backward pass checks the span of the
indices. When they cover at most 64 consecutive rows (`SPAN`), the gradient is one masked sum per row
of the span. That is deterministic (plain reductions) and costs 64 passes over the gradient at most,
whatever the duplication. Otherwise it is the regular scatter. Used for the frame lookups
(`interp.frame`), the orbit table (`Orbit.vectors`) and the element curvatures (`Orbit.curvature`).
Two alternatives were measured and rejected: `segment_reduce` (it also sums each segment serially:
6–11 ms for 20 rows) and a one-hot GEMM (fp64 GEMM is slow on this card: 28 ms for 100 rows).
Gathering the observer quantities once per column instead of per node (`TorchWake._obs_nodes`) was
also tried. It changed nothing measurable (89 s) and stays because it is no slower and does less work.

| coarse 20k dipole, deterministic | forward | backward | ratio |
|---|---|---|---|
| before | 8.6 s | 132.8 s | 15.5× |
| masked-sum backward for tables of ≤ 24 rows only (first version) | 8.7 s | 86.3 s | 9.9× |
| span-based masked sum for every lookup above | 11.0 s | **22.2 s** | **2.0×** |

The gradients are the same as before to all printed digits (⟨W⟩ = −0.032911714, dW/dθ =
−1.16312984e-01, dW/dσ_z = 9.20702209e+02). Tests: `test_take_gradient_matches_indexing`, plus the
torch backend, differentiable and beam-parameter suites (23 passed, including CUDA plain and
compiled).

Why the 1e6 chicane of §10 had a backward pass of only 0.6× its forward pass is not verified. Its
forward pass also ran the 1e6-particle numpy structure, which makes the ratio smaller. The 20k chicane with compilation, f = 1 of the chirp scan (§19), took 1463 s
for its 2D + 1D gradient runs before this fix.

**Addendum: checkpointing + `torch.compile` on the chicane.** With the new gather, the compiled
chicane gradient run failed in the backward pass with `CheckpointError` ("recomputed values have
different metadata"). The compiled integrand has several cached graphs (one per chunk shape class),
and dynamo's LRU reordering of them let a recomputed chunk run a different graph than in the forward
pass. `TorchWake` now turns the reordering off when compiling (`_set_lru_cache(False)`). The compiled
dipole needed no fix (forward 16 s, backward 20 s), and with the fix the chicane runs again
(f = 1 of §19: 664 s for 2D + 1D, against 1463 s before the gather fix).

## 19. The 1D/2D gap of the chicane gradient: a chirp scan (2026-11-30)

**Question.** On the chicane, d⟨ΔE⟩/dθ is 4.5× larger in 2D than in 1D (§13). Is that physics of the
compressed, tilted beam, or numerics?

**Setup** (`test/gpu_diff/chicane_chirp_scan.py`). The coarse 20k chicane of §5, compiled, on the GPU.
The initial z:pz shear is scaled by f (f = 1: the benchmark, h = −36 /m, close to full compression;
f = 0: no compression). θ drives all four bends.

| f | h [1/m] | 2D ⟨ΔE⟩ [keV] | 1D ⟨ΔE⟩ [keV] | 2D d⟨ΔE⟩/dθ [keV/rad] | 1D d⟨ΔE⟩/dθ | 2D/1D energy | 2D/1D gradient |
|---|---|---|---|---|---|---|---|
| 1 | −36 | −2776.8 | −1745.4 | −3.545e6 | −7.862e5 | 1.59 | 4.51 |
| 0.5 | −18 | −367.8 | −298.1 | −1.223e4 | −1.379e4 | 1.23 | 0.89 |
| 0.25 | −9 | −217.2 | −222.3 | +1.783e4 | −5.950e3 | 0.98 | −3.0 |
| 0 | 0 | −147.1 | −184.5 | −3.419e3 | −3.162e3 | 0.80 | 1.08 |

- **f = 1:** the large gradient comes from running close to full compression. There the peak
  current, and with it the CSR, is very sensitive to θ, and the bunch is shortest and most tilted
  in B3–D3. That is where 2D and 1D differ most (4× in the energy loss in B3–D3,
  DFCSR_2D_methods §9.2). The 4.5× gap appears only in this regime; at f = 0.5 and f = 0 the two
  gradients agree to 11% and 8%. So the gap is a property of the strongly compressed, tilted beam,
  not a fixed discrepancy between the models.
- **f = 0:** 2D loses 20% less energy than 1D. This lattice starts only 0.1 m before B1 with no
  prehistory, which is known to understate the 2D first-bend wake (§9.2 of the methods).
- **f = 0.25:** the 2D gradient has the opposite sign to 1D. This is **not** physics; see the check
  below.

**The θ check at f = 0.25** (`chicane_theta_scan.py`):

| | value [keV/rad] |
|---|---|
| autodiff (structure frozen) | +1.78319e4 |
| central differences, structure replayed, θ ± 1e-4 | +1.78310e4 |
| 1D: autodiff / free-structure central difference ±2% | −5.950e3 / −5.951e3 |

Free-structure 2D forward runs (each deciding its own structure):

| θ change | −2% | −1% | −0.5% | 0 | +0.5% | +1% | +2% |
|---|---|---|---|---|---|---|---|
| 2D ⟨ΔE⟩ [keV] | −215.16 | −221.19 | −218.40 | −217.16 | −217.34 | −225.70 | −230.27 |

The kick count is 77 at every point. The autodiff gradient is exactly the derivative of the
frozen-structure map. But the coarse 2D result jumps by up to 8 keV (4%) between θ values 0.5% apart.
The trend over ±2% is about −7.8e3 keV/rad, the same sign as 1D. The jumps come from the discrete
decisions that change with θ at fixed kick count (layout node counts, x′ refinement selection,
history thinning or the frame). Which one has not been identified yet.

**Consequence.** On this coarse setup a 2D gradient is meaningful only where the parameter
sensitivity is large compared with the structural jumps. At f = 1 the slope is 200× larger
than these steps; at f = 0.25 it is not. Before using 2D gradients for optimisation in a weakly
sensitive regime, the structure jumps have to be made small (finer settings) or removed (smooth
structure decisions). **OPEN (answered in §23: quadrature aliasing in the D3 drift, not structure):** identify the jumping decision by comparing the recorded structures
of neighbouring θ runs.

## 20. The thin-beam "deficit" is physics: an expanding beam's ρ·div v (2026-11-30)

**Mechanism.** §17 found the 2D wake of a thin beam 8–18% below the analytic steady state, and
called it OPEN and probably numerical. It is physics. The beam in those runs expands transversely:
- through its betatron divergence (σx was made small by a small β at fixed emittance: β = 1 m for
  1 µm), and
- through the dispersion acting on its energy spread. At the exit η ≈ s²/2R ≈ 0.2 m, so σδ = 1e-5
  gives a 2 µm x spread, correlated with x′ (x′ = R26 δ, R26 ≈ R16/s), whatever σx is.

An expanding beam's own transverse electric field does work on the outward-moving particles,
e·E_x·v_x. This is the ρ·div v term (W2) of the 2D formula. It is not suppressed at large γ, and
for an expanding beam it gives energy to the particles, which reduces the net loss. Steady-state 1D
theory has no such term. Estimate: relative to the steady-state CSR, the term is about
0.8·(div v)·R^(2/3)·σz^(1/3) ≈ 14% for div v ≈ 1/m, the same size and sign as the deficit. When
σx falls below η·σδ the expansion rate no longer depends on σx, which is why the deficit saturates.

**Tests** (`test/gpu_diff/thin_beam.py`, numba CSR2D on the CPU, mid preset, 200k particles; ⟨W⟩_exit
relative to the analytic steady state):

| variant (σx = 1 µm unless noted) | result |
|---|---|
| base (β = 1 m, σδ = 1e-5) | 0.823 |
| 4× x′ nodes; 2× s′ nodes; near cell /4; near grading /4; patch radius ×2 and ×0.5 | 0.823 – 0.824 (all) |
| integration by parts (ibp), also with 2× u bins or half the smoothing | 0.821 – 0.825 |
| half the smoothing (normal form) | 0.949 |
| 2× / 4× u bins (normal form) | 1.156 / 4.364 (1e6 particles: 3.449) |
| 2× / 4× u bins at the same physical smoothing | 0.814 / 0.782 (z smoothing also 2× / 4×: −1% / −8%) |
| parallel beam, β = 100 m (σδ = 1e-5) | 0.776 |
| same, 10× lower charge | 0.776 |
| parallel, **σδ = 1e-7** | **0.977** (beam 1 → 1.34 µm from the CSR's own δ) |

| σx (parallel, β = 100 m) | σδ = 1e-5, 0.1 nC | σδ = 1e-7, 0.1 nC | σδ = 1e-7, 0.01 nC |
|---|---|---|---|
| 3.2 µm | 0.920 | **0.9998** | |
| 1 µm | 0.776 | 0.977 | |
| 0.32 µm | 0.730 | 0.826 (0.32 → 1.12 µm from the CSR's δ) | **0.9977** |

Once the beam does not expand, the 2D wake matches the steady state to 0.2% down to σx = 0.32 µm
(σx/σz = 0.006). The integration (x′, s′, near region, patch, reach) was never the issue.

**A separate, numerical finding.** The normal (shipped) longitudinal form becomes unstable when the
transverse deposit smoothing is small: 0.05σξ (600 u bins with 3-bin smoothing) gives 4.4× at 1 µm,
and even at σx = 10 µm it gives −2.7× instead of 0.99. It is not plain shot noise: 5× the particles
reduces it only 1.4×. Integration by parts stays at the base value under the same changes. The
default (150 u bins, 3-bin smoothing = 0.2σξ) is far from that regime: there the two forms agree to
0.2% at σx = 1, 3.2 and 10 µm. At 10 µm, 2× u bins still moves the normal form by 1.7%
(0.988 → 1.005).

**What changes.** §17's "2D underestimates thin beams" is withdrawn. The dipole gradient check of
§17 (σx = 10 µm, β = 100 m, σδ = 1e-5) has η·σδ = 2 µm against 10 µm, a ~1% effect that is part of
its 0.987. For a clean 1D/analytic benchmark, use a parallel beam (large β) with negligible energy
spread.

## 21. MPI ranks sharing one GPU (2026-12-01)

**Why.** On the GPU about half of each BC20 kick is still CPU work: layout bookkeeping, the
near-adapt node construction and the x′ refinement selection (§14–15). Each mesh point's layout is
independent, and the MPI split by mesh point (interleaved, `calculate_2D_CSR_parallel`) already
works with the torch backend. So several ranks on one GPU should parallelise the CPU part with no
code change.

**Setup.** `profile_bc20.py 20 --deposit --mpi`: Indranil's b176_v2, the first 20 m (118 kicks,
2459 steps), RTX 5000 Ada, compiled, GPU bands and deposit, 4 CPU threads per rank. Rank 0 writes the
config and broadcasts its path. The timings are rank 0's.

| per kick / step [s] | 1 rank | 4 ranks | 8 ranks | 4 ranks + MPS |
|---|---|---|---|---|
| **run (first 20 m)** | **712 s** | **620 s** | **816 s** | **602 s** |
| kick total | 4.77 | 3.39 | 3.42 | 3.21 |
| … x′ refinement | 1.90 | 0.93 | 0.60 | 0.54 |
| … layout (all) | 1.37 | 0.68 | 0.87 | 1.40 |
| … near-adapt construction | 0.67 | 0.30 | 0.38 | 0.75 |
| … GPU band solves | 0.24 | 0.39 | 0.63 | 1.13 |
| … base evaluation pass | 0.49 | 0.51 | 0.33 | 0.21 |
| tracking, per step | 0.028 | 0.038 | 0.070 | 0.039 |
| snapshot, per snapshot | 0.083 | 0.137 | 0.279 | 0.141 |
| layout time per rank (whole run) | 162 s | 57–80 s | 65–102 s | 57–165 s |
| peak GPU memory per rank | | 1.3 GB | 1.3 GB (allocator OOM retries) | 1.3 GB |

The per-stage times under MPS are distorted: a synchronisation can wait for other clients' kernels.
Only the totals are comparable.

**What it shows.**
- **The CPU work divides, the GPU work doesn't.** The refinement bookkeeping and the near-adapt
  construction get 2–3× faster per rank at 4 ranks; not 4×, because of fixed per-kick costs and 4
  ranks × ~2.7 busy cores. The GPU kernels of all ranks share the card, so their total time per
  kick stays the same, and time-slicing between processes adds overhead (band solves 0.24 → 0.39 s).
- **Every rank tracks and deposits the whole beam.** That replicated work grows with the rank count:
  at 8 ranks tracking plus snapshots cost twice as much as at 1, and the card ran out of memory and
  the allocator retried.
- **Best on this card:** 4 ranks with MPS, 1.18× (712 → 602 s). MPS lets the kernels of different
  processes run concurrently instead of time-slicing; it gains 3% over plain sharing.

**Projection for an H100.** There the GPU part shrinks about 6–10×, so the CPU part is a larger
share and sharing helps more. My estimate is 1.5–1.7× at 4 ranks, i.e. one H100 from about 12–17
min to about 8–11 min for the full BC20. To get to the ~4–6 min of a GPU-bound run, the CPU layout
has to move onto the GPU itself (the near-adapt construction and the refinement selection first).
With several GPUs, the tracking and deposit that every rank repeats would have to be split by
particles.

## 22. The CPU layout work onto the GPU: refinement selection and near-adapt (2026-12-01)

**Profile before** (first 10 m of BC20, 57 kicks, `profile_bc20.py 10 --deposit`, finer timers): per
kick, x′ refinement 2.05 s (GPU column sums 1.34, the numpy selection 0.62); layout 1.46 s, of which
the near-adapt construction 0.77 s (scan 0.30, final nodes 0.07, round bookkeeping ~0.4), and ~2000
single-point numba density lookups (0.23 s), most of them the observers' vx.

**Changes** (torch backend only; the numba path is untouched):
- **x′ refinement selection on the device** (`evaluate._select_t`, `_refine`). The greedy per-group
  selection runs on the device: a stable sort by (group, −error), cumulative sums, segment starts by
  `cummax`. The gross sums for the budgets come from an `index_add` on the device, so the full
  column arrays are no longer copied to the CPU twice per round; only each round's active indices
  come back, for the structure record. On 300k random columns with ties it makes the same decisions
  as the numpy `_select`, 8 ms against 70 ms.
- **Near-adapt construction on the device** (`near_adapt_t`). The scan uses the GPU band solve in a
  new tensor mode (`BandSolver.solve(..., as_tensor=True)`) and the torch interpolant on the kick's
  device history, which is shared with the evaluation, so it is uploaded once. The splitting rounds
  run on flat device tensors (bincount, stable sorts for the (segment, s′) merge, repeat_interleave).
  The final per-segment placement (`_final_nodes`) stays in numba: its grading is a sequential,
  nonlinear recurrence, and its inputs are a small copy.
- **Observer vx in one call** (`TorchWake._layouts`). It was one numba call per mesh point. Now it is
  one vectorised call, with `CSR2D._observer_vx`'s arithmetic elementwise, so the values are the same.

**Checks.** `test_torch_band_solver_reproduces_the_layout` now runs on CPU and CUDA: the same node
counts at every point, nodes and band edges equal to numba's to 1e-10. The torch backend and
differentiable suites pass (20 tests).

**Profile after** (same 10 m):

| per kick [s] | before | after |
|---|---|---|
| **run (first 10 m)** | **358 s** | **280 s (−22%)** |
| kick total | 5.06 | 3.69 |
| x′ refinement | 2.05 | 1.34 (GPU column sums 1.31) |
| layout (all) | 1.46 | 0.83 |
| … near-adapt construction | 0.77 | 0.23 (scan 0.10, final nodes 0.08) |
| … numba density lookups | 0.23 | 0.01 |
| base pass / patch / band solves (GPU) | 0.54 / 0.17 / 0.24 | 0.54 / 0.17 / 0.21 |

About 0.7 s of CPU work per kick remains: the Python layout generators ~0.3 s, assembling the column
tables in `_layouts` ~0.17 s, the wake mesh 0.15 s. About 2.3 s is GPU work, so on this card the run
is now GPU-bound.

**Projection.** On an H100 the GPU part should shrink 6–10×, to ~0.3 s per kick, so a kick costs
~1.0 s. The full BC20 (315 kicks plus ~1–2 min of tracking and deposits) would then take ~6–8 min on
one H100. This is an estimate, not measured. The full-run check on the RTX follows below.

**Full BC20 check** (Indranil's b176_v2, 1e6 particles, 315 kicks, RTX 5000 Ada, compiled, GPU bands
and deposit; output in `benchmark_results/bc20_indranil/runs_gpu_2026-12-01/`):

| | 28 Nov GPU run (§12) | 1 Dec GPU run |
|---|---|---|
| run time | 44.2 min | **26.3 min** |
| ⟨ΔE⟩ vs CSR off | −23.8380 MeV | −23.8384 MeV |
| σ_E at the end | 45.2103 MeV | 45.2108 MeV |
| σ_x at the end | 295.28 µm | 295.29 µm |

Along s the two runs differ by at most 6e-8 in the mean energy, 2e-5 in σ_E and 7e-5 in σ_x. That
is the level of the round-off ties in the layout and refinement decisions. The Mac numba run gives
−23.834 MeV. The 26.3 min matches the ~25 min predicted from the 10 m profile.

**Housekeeping (2026-12-10).** The scripts `test_xi_bands.py`, `test_two_branch_bands.py` and
`test_xi_bands_equiv.py` were deleted. They called the single-band locator `_retarded_xi_band` and
toggled the `xi_bands` option, both removed in the 2026-11-27 cleanup, so they could no longer run.
Their results are recorded in progress_comoving_interp.md.

## 23. The jumps of the coarse 2D chicane result were quadrature aliasing, not structure (2026-12-10)

**What was open (§19).** On the coarse 20k chicane at a quarter of the benchmark chirp (f = 0.25), the
free-structure ⟨ΔE⟩ jumped by up to 8 keV between θ values 0.5% apart, and the autodiff gradient had
the wrong sign. The suspect was the discrete structure: node counts, refinement choices, snapshot
thinning, frames.

**Mechanism found.** The jumps are in the values, not the structure. After B3 the source of the drift
wake is a thin oblique strip of the retarded beam above the causal edge. As θ changes, the strip moves
relative to the quadrature nodes. The coarse layout (60 x′ nodes, 100 near and 100 far s′ columns)
samples it with an aliasing error that changes rapidly with θ. With the structure frozen the
integrand still slides across the fixed nodes, so a frozen-structure run shows the same jumps. With
finer integration the D3 energy agrees with 1D and varies smoothly.

**Evidence** (`test/gpu_diff/chicane_structure_diff.py`, `chicane_theta_scan.py`; RTX 5000 Ada; 77 kicks
in every run):

1. **The structure of neighbouring runs.** Between θ(1 + 0.5%) and θ(1 + 1%) the kick positions are
   identical, the snapshot sets are identical, and the x′ refinement is off in this setup. The layout
   column counts differ by about 0.1%. The 8.4 keV change comes from eight consecutive kicks in D3
   (s = 10.0–11.7 m), each by 0.7–1.2 keV; the other kicks change by about 0.025 keV.
2. **The structure swap.** θ(1 + 1%) run with the structure recorded at θ(1 + 0.5%) gives
   −227.45 keV, against −225.70 with its own structure and −217.34 at θ(1 + 0.5%). So the change
   survives a frozen structure.
3. **A fine θ scan, +0.5% to +1%, in 0.1% steps.** The change per step is −1.41, −1.88, −1.97, −1.64
   and −1.47 keV: a smooth, steep ramp, not a step. Its slope is about −3.5e4 keV/rad, against the
   autodiff +1.78e4 at θ₀.
4. **1D in D3** (the 8 kicks in 9.9 < s < 11.8 m):

| ⟨ΔE⟩ in D3 [keV] | θ₀ | θ + 0.5% | θ + 1% |
|---|---|---|---|
| 1D | −19.37 | −19.42 | −19.48 |
| 2D coarse (60 x′, 100/100 s′) | −13.21 | −11.49 | −17.96 |
| 2D fine (200 x′, 400/400 s′) | −20.07 | −19.88 | −19.55 |

5. **The total and the gradient at fine integration:**

| | θ₀ | θ + 0.5% | θ + 1% |
|---|---|---|---|
| 2D coarse, total ⟨ΔE⟩ [keV] | −217.16 | −217.34 | −225.70 |
| 2D fine, total ⟨ΔE⟩ [keV] | −223.99 | −225.67 | −227.22 |

| f = 0.25, d⟨ΔE⟩/dθ [keV/rad] | coarse | fine |
|---|---|---|
| autodiff (frozen structure) | +1.78e4 | −8.72e3 |
| finite differences, structure replayed | +1.78e4 | −8.73e3 |
| free-structure scan, ±0.5% (left / right) | −7.8e3 (±2%; jagged) | −7.36e3 (−7.75e3 / −6.96e3) |
| 1D | −5.95e3 | −5.95e3 |

**What this means.**
- The structure-freezing approximation is not what broke the coarse gradients. With a resolved
  quadrature, autodiff agrees with the replayed finite differences to 1e-3. It is 18% steeper than the
  free-structure slope, which still shows curvature at ±0.5%. That 18% is what the frozen-structure
  terms and the remaining 20k-particle and resolution effects leave.
- A gradient needs the quadrature resolved on the scale over which the parameter moves the source.
  That is stricter than resolving the forward value at one point: the coarse total was off by only
  3%, but its θ-dependence was wrong in sign. The test is cheap: an aliasing-dominated setup shows a
  jagged free-structure scan, or a disagreement between the free scan and autodiff.
- The 4.5× 1D/2D gradient gap at f = 1 (§13, §19) was measured on the same coarse setup. It should be
  re-measured at fine integration before it is interpreted.

**OPEN, narrowed:** the 18% gap between autodiff and the free-structure slope at fine integration;
and an aliasing-robust integration in drifts (finer drift nodes, or nodes that move with the source
strip).

## 24. The BC20 gradient: the backward pass of the integrand's table lookups (2026-12-11)

**Symptom.** The first BC20 gradient (Indranil's b176_v2, 2e5 of the 1e6 particles, the production
recipe, segment checkpointing with k = 10; `test/gpu_diff/run_bc20_gradient.py`) to s = 3.01 m
(37 kicks) worked, but slowly: forward pass (no graph) 169 s, segmented gradient 46 705 s (13 h), peak
GPU memory 8.3 GB. The result: ⟨ΔE⟩ = −2.665 MeV, d⟨ΔE⟩/d z_scale = 2.14 MeV, d/d espread_scale =
0.50 MeV, d/d chirp = 5.1e-5 MeV m, and the 9 profile-knot gradients.

**Mechanism.** Each kick is recomputed once in the reverse sweep, as designed (9.4 s and 3.9 s for the
first two), but the backward pass of a segment did not finish in 15 min. Stack samples of the
autograd thread (py-spy) were all in `gather.take`'s backward. The backward pass of a lookup
`table[idx]` adds the gradient of every node into the row it read. PyTorch's deterministic CUDA
scatter for that sums each run of equal indices serially, so millions of nodes reading the same few
rows make it slow. §18's masked-sum fast path covered only lookups spanning ≤ 64 rows. On BC20 the far
regions reach metres back and the history keeps many snapshots, so the orbit-table and frame lookups
span hundreds to thousands of rows. They fell back to the slow scatter, about 70 ms per call and
~7000 calls per kick, and the span check synchronised the device on every call.

**Fix 1: the embedding backward.** `take`'s backward is now `aten.embedding_dense_backward`, the
scatter of an embedding lookup. It splits long runs of equal indices into parallel pieces, is
bit-identical over repeated calls, and needs no span check:

| backward of a lookup, 5e5 heavily duplicated indices | index_put (accumulate) | embedding backward |
|---|---|---|
| orbit-like table, 2040 × 6, indices over 400 rows | 29.3 ms | 1.5 ms |
| frame-like table, 300 × 2 | 31.0 ms | 1.7 ms |
| field grid, 300 000 × 5 | 10.2 ms | 0.95 ms |

The results are the same to 1e-11 (summation order). The 300k-row field-grid gather of the
interpolation now goes through `take` as well.

**Fix 2: lookups out of `torch.compile` in gradient mode.** Inside a compiled region Inductor
decomposes the embedding backward back into an accumulating `index_put_`; the generated backward
graph had 171 of them. A compiled `take` costs 60–76 ms per call, an eager one 3.5 ms. `take` now
calls the autograd function through `torch.compiler.disable` only when the table requires a gradient
and gradients are recorded. A run without gradients still traces the plain gather into the fused
kernel, so the forward speed of production runs is unchanged. In gradient mode the compiled
integrand is broken into pieces at each lookup.

**Also:** `use_duck_shape = False` when compiling. Coincidentally equal dimensions (100 history u bins,
a 100-node chunk axis) had become guards, and the varying chunk shapes of a recomputed segment broke
them: 18 recompilations in the first 0.5 m, 7 without duck shaping.

**Where it stands** (first 0.3 m of BC20, 20k particles, compiled):

| | before | after both fixes |
|---|---|---|
| recompute of one kick (with graph) | 4–9 s | ~20 s (the graph breaks) |
| backward of a segment (2–3 kicks) | > 15 min (did not finish) | 288 s / 411 s, ~140 s per kick |

That is still ~35× the forward kick; a full BC20 gradient would take ~14 h. What dominates now is not
yet known. An operator profile of 0.15 m was stopped because the machine ran low on memory (the
profiler keeps every event). **OPEN.**

Tests: `test_take_gradient_matches_indexing` (tiny to large tables, heavy duplication, repeated
backward passes bit-identical) and the torch backend, differentiable and beam-parameter suites pass
(24).

## 25. The chicane θ scan with the current recipe; the lookup as a custom operator (2026-12-11)

**The lookup as a custom operator.** §24 kept `take` out of `torch.compile` in gradient mode,
which broke the fused integrand into eager pieces. `take` is now a registered custom operator,
`pydfcsr::take`, whose backward is a second one, `pydfcsr::take_backward` (the embedding scatter).
Inductor treats both as opaque: it neither decomposes them into `index_put` nor breaks the graph
around them. A compiled lookup with its backward: 1.74 ms (60–76 ms decomposed, 3.5 ms eager); same
gradient as eager; `gradcheck` passes.

**The scan** (`test/gpu_diff/chicane_recipe_scan.py`, `chicane_recipe_figure.py`; results in
`benchmark_results/gpu_diff/chicane_recipe_scan.json`). The benchmark chicane with the current
reference recipe of run `2dRp`:
- peak frame, z smoothing capped at 0.1 FWHM, charge mesh 12 × 40;
- `near_adapt` with the error-based x′ refinement everywhere, 100 x′ nodes;
- 20 m prehistory.

2e5 particles, the initial shear scaled by f, θ on all four bends; GPU, compiled, bands and deposit
on the device. Free-structure forward runs took 87–121 s.

| θ change | −2% | −1.5% | −1% | −0.5% | 0 | +0.5% | +1% | +1.5% | +2% |
|---|---|---|---|---|---|---|---|---|---|
| f = 0.25: ⟨ΔE⟩ [keV] | −227.40 | −229.64 | −231.80 | −233.91 | −236.12 | −238.18 | −240.20 | −242.12 | −244.19 |
| f = 1: ⟨ΔE⟩ [keV] | −1965.2 | −2122.6 | −2305.9 | −2519.4 | −2774.4 | −3084.6 | −3465.6 | −3953.4 | −4593.8 |

Both curves are smooth. The jumps of the coarse setup (§23) are gone with the current recipe.

The central slopes (±0.5%) are −8.85e3 keV/rad (f = 0.25) and −1.17e6 keV/rad (f = 1). The coarse
setup gave −3.5e6 keV/rad at f = 1, so the "4.5× 1D/2D gradient gap" of §13 was largely the coarse
setup.

**The gradient, f = 0.25, θ₀** (segment checkpointing, k = 22; 1603 s; peak GPU memory 16.8 GB):

| d⟨ΔE⟩/dθ [keV/rad] | value |
|---|---|
| slope of the free-structure curve (±0.5%) | −8.85e3 |
| autodiff, structure frozen | −1.587e4 |
| central differences, structure replayed (θ ± 1e-4) | −1.584e4 |
| 1D | −5.95e3 |

Autodiff is the exact derivative of the frozen-structure map: it agrees with the replayed finite
differences to 2e-3. But that slope is **1.79×** the slope of the actual curve. With the current
recipe, the structure that follows the beam as θ changes contributes most of the derivative, and
freezing it drops that part. In the fine-integration setup of §23 the two differed by 18%.

The f = 1 gradient ran out of the 32 GB.

**A correction.** Slide 14 first showed the §23 autodiff slope (−8.72e3, fine-integration setup)
drawn on this recipe curve, where it agreed with the scan to 1.4%. That compared quantities from two
different setups. The same-run tangent replaced it.

**Two problems are open:**
1. Gradient runs with the recipe are slow (27 min for one point, against ~2 min for a forward run)
   and memory-heavy.
2. The frozen-structure slope is not the slope of the curve.

**Addendum: what makes the frozen slope differ from the curve's** (`test/gpu_diff/chicane_structure_attrib.py`;
chirp × 0.25, 2e5 particles). For each variant the frozen slope is from central differences with the
structure replayed (θ ± 1e-4; equal to autodiff to 2e-3, as above), so no backward pass is needed. The
free slope is from free runs at θ(1 ± 0.5%).

| recipe variant | ⟨ΔE⟩ at θ₀ [keV] | frozen slope [keV/rad] | free slope [keV/rad] | frozen / free |
|---|---|---|---|---|
| full recipe | −236.12 | −1.58e4 | −8.85e3 | 1.79 |
| rms frame instead of peak | −237.79 | −1.17e4 | −7.78e3 | 1.50 |
| uniform mesh instead of charge mesh | −235.30 | −1.54e4 | −8.69e3 | 1.78 |
| no prehistory | −227.11 | −1.34e4 | −8.21e3 | 1.63 |
| no x′ refinement (adaptive near s′ nodes kept) | −227.04 | −3.93e5 | −7.31e3 | 54 |
| no adaptive near nodes (refinement off too) | −227.07 | −3.92e5 | −7.67e3 | 51 |
| §23: fine integration (200 x′, 400 s′), coarse deposit, 20k | −223.99 | −8.73e3 | −7.36e3 | 1.18 |

**Mechanism.** The gap is the derivative of the quadrature error of a frozen x′ layout. In a free run
the x′ bands are re-solved for the current beam, so the nodes follow the retarded beam: the
quadrature error is small and changes slowly with θ. A frozen run keeps the θ₀ bands and nodes, and
the retarded beam slides across them. The frozen map's derivative then includes the derivative of
the quadrature error, roughly (error amplitude / node spacing) × (how fast the beam moves across the
nodes). Its size depends on the resolution of the integrand relative to the x′ node spacing:
- recipe without refinement, a sharp 300 × 300 deposit on 100 x′ nodes: 54×;
- recipe with the error-based refinement, which shrinks the error and so its derivative: 1.79×;
- the §23 setup, a smooth 100 × 150 deposit on 200 x′ nodes: 1.18×.

The pieces of structure that follow the beam are second-order here:
- the peak frame's window and smoothing cap: 1.79 → 1.50 when removed;
- the charge mesh: no change;
- the adaptive near s′ nodes: no change;
- the prehistory: a control.

**The "coincidence".** Slide 14's first version put the §23 frozen slope (−8.73e3) on the recipe
curve (−8.85e3), 1.4% apart. It is not a structural agreement. A frozen slope approaches the true
slope only as the x′ layout resolves the integrand. The §23 setup's smooth deposit on fine nodes put
its frozen slope within 18% of its own curve, and its curve's slope happens to be within 20% of the
recipe's (different deposit, frame and prehistory). The 1.4% is the combination of those two
differences, with opposite signs.

**Consequence for the fix.** The frozen part to make differentiable is the x′ band edges: recompute
them in torch from the current retarded frame, and freeze only the node counts, fractions and
refinement choices. Then the nodes move with the beam, the frozen map's quadrature error no longer
slides, and autodiff should approach the free slope at the recipe's resolution.

## 26. Where the frozen-structure slope goes wrong: x′ resolution in the drift after B3, then band edges (2026-12-11)

**Question.** §25 found autodiff (= the frozen-structure slope) 1.79× the slope of the free-structure
curve at chirp × 0.25 with the recipe, and 54× without the x′ refinement. Which frozen piece of the
layout causes it, and does making it move with the beam close the gap?

**Mechanism, in short.** A replay keeps every node where it was at θ₀. Where an integrand has
structure the nodes do not resolve, and that structure moves when θ changes, the quadrature error at
fixed nodes changes quickly with θ even though the converged integral does not. A free run places
new nodes for every θ, so its error does not track θ that way. The excess frozen slope is the θ-derivative of
that error. It sits almost entirely in one place: observers in the 5 m drift after B3 looking back at
the beam in B2 through the oblique band, columns whose x′ integrand 100 nodes do not resolve. More x′
nodes remove it. What is left after that (about 20%) is a real θ-dependence of quantities the replay holds fixed. The
band edges are one: they cut the integrand off where it is not zero, and re-solving them for the
current beam recovers about two thirds of it.

**Tools (experimental, off by default; torch_backend/evaluate.py).**
- `PYDFCSR_REBAND=1`: in a replay, re-solve each column's x′ band edges for the current beam
  (`TorchWake._reband`), keeping the column set, node counts, fractions and refinement choices. At θ₀ it
  reproduces the free run exactly (−236.1213 keV; −227.0434 without refinement).
- `PYDFCSR_SPLIT=1`: per compute call, the mesh sum of dE split into far / near / extra regions
  (previous bend, straight, drift-causal) / polar patch (`evaluate.SPLIT_LOG`).
- `PYDFCSR_DUMP_AT=<t>`, `PYDFCSR_DUMP_FILE`: per-column contributions of one kick.
- Scripts in test/gpu_diff: `chicane_slope_by_kick.py` (per-element slope), `chicane_slope_by_region.py`
  (per-element and per-region), `chicane_column_dump.py` (one kick, per column), `chicane_free_fd.py`
  (free slope for smaller steps); `chicane_structure_attrib.py --reband` and new variants. Results in
  benchmark_results/gpu_diff/chicane_structure_attrib.txt, chicane_slope_by_{kick,region}_*.{txt,json}.

**1. Re-solving the band edges at 100 x′ nodes closes only part of the gap** (chirp × 0.25, keV/rad):

| recipe variant | frozen | band edges re-solved | free |
|---|---|---|---|
| recipe (100 x′, refinement) | −1.58e4 | −1.27e4 | −8.85e3 |
| no x′ refinement | −3.93e5 | −2.14e5 | −7.31e3 |

**2. Where along the lattice** (no refinement, rebanded replay vs free, contribution to d⟨ΔE⟩/dθ):
B1 −150 / −150, D1 −1263 / −1460, B2 −1928 / −1602, D2 −7.0e3 / −344, B3 −4.0e3 / −2.3e3,
**D3 −1.96e5 / +2.7e3**, B4 +1.9e3 / −411, Df −6.3e3 / −3.7e3. D3 (the drift after B3) carries 91%;
the error builds up from just after B3's exit and is 1–2e4 per kick over 8–12 m. D1, the drift after B1,
is fine.

**3. Which region** (same runs, mesh sum of dE per region, MeV/m/rad, replay / free): in D3 the extra
regions (here the drift-causal region, sources before B3's entrance) give −3.10e5 / +5.1e3 and the far region
−6.7e4 / −8.1e3; near region and patch agree. Refining the drift-causal s′ grading 5× (0.005 → 0.001)
changes nothing (−3.108e5), so it is not s′ resolution.

**4. Which columns** (one D3 kick, s = 10.47 m, per-column dump): the extra region's slope (−4.5e4 on a
value of −3.05) is spread over all its columns (the top 1% carry 4%), all of the same sign, with
the band edges essentially unmoved. It is a smooth derivative, not a jump: h = 1e-5 gives the same slope
as 1e-4. With 400 uniform x′ nodes the same kick gives:

| region | 100 x′: value / slope | 400 x′: value / slope |
|---|---|---|
| extra | −3.05 / −4.5e4 | −2.87 / −2.8e2 |
| far | −0.71 / −2.3e3 | −0.70 / −89 |

The value moves 6%: 100 nodes were not converged in these columns. The B2 sources' x′ integrand has
structure that slides *inside* the band as θ changes, so moving the band edges alone cannot follow it.

**5. The full recipe vs x′ resolution and the near region** (chirp × 0.25):

| setup | ⟨ΔE⟩(θ₀) [keV] | frozen | re-solved | free (±0.5%) | frozen / free | re-solved / free |
|---|---|---|---|---|---|---|
| recipe, 100 x′ | −236.12 | −1.58e4 | −1.27e4 | −8.85e3 | 1.79 | 1.43 |
| recipe, 400 x′ | −236.07 | −1.05e4 | −9.36e3 | −8.76e3 | 1.20 | 1.07 |
| recipe, 800 x′ | −236.07 | −1.05e4 | −9.38e3 | −8.76e3 | 1.20 | 1.07 |
| 400 x′, near cells 4× finer | −236.04 | −1.05e4 | −9.29e3 | −8.75e3 | 1.20 | 1.06 |
| 400 x′, near_adapt off | −236.01 | −1.14e4 | −1.09e4 | −8.68e3 | 1.32 | 1.26 |

The free result barely moves with resolution (0.02% in ⟨ΔE⟩, 1% in the slope); only its frozen
derivative does. Beyond 400 x′ nodes and with a finer near region, the ratio plateaus at 1.20 (1.07
re-solved). A plateau that does not shrink with resolution is not quadrature error: it is a true
θ-dependence held fixed in the replay. The free slope itself depends on the step a little: −8.76e3
(±0.5%), −8.88e3 (±0.25%), −8.96e3 (±0.1%). Against the ±0.1% value the re-solved slope is 1.045× and
the frozen one 1.17×.

**Answer to "is the agreement a coincidence".** The frozen slope = true slope + d(quadrature error
at fixed nodes)/dθ. A finer setup shrinks the second term, so it lands near the truth. That is why the §23 fine
setup came close and the 100-node recipe did not: not a coincidence of the physics, but a matter of
resolution. A coarse layout can have a smooth, accurate value curve and still a wrong frozen derivative.

**Next.**
- The remaining 4–7% after re-solving the edges: the other outer bounds that truncate a non-zero
  integrand and depend on θ (the far reach n_fl·L_f with L_f(σz), the causal edge, the near/far bounds
  s3, s4, the patch radii), the peak-frame window, the charge mesh. Test each by re-solving it in the
  replay, as for the band edges.
- Then make the band edges differentiable in torch (they are re-solved in numpy here, so the replay
  has them but autodiff does not), and pick the gradient recipe: 400 x′ nodes, or a tighter
  `x_adapt_tol` instead of uniform nodes; 400 x′ costs about 2 min per forward run on the RTX 5000.

**Paused (2026-12-14), at the user's request, to run BC20 on Sergei's beam.** State when picking it up again:
- The experimental switches (`PYDFCSR_REBAND`, `PYDFCSR_SPLIT`, `PYDFCSR_DUMP_AT`) are committed in
  evaluate.py, off by default; nothing in a normal run changes.
- Open: (1) the remaining 4–7% after re-solving the band edges (candidates listed under Next above);
  (2) differentiable band edges in torch; (3) the gradient recipe (400 x′ or a tighter `x_adapt_tol`);
  (4) gradient speed and memory (27 min and 16.8 GB per recipe point at k = 22; f = 1 OOMs);
  (5) the final figure, free curves with matching autodiff tangents for both chirps.
- The 50 MB per-column dumps `chicane_column_dump_no_xrefine{,_x400}_10.471.npz` are untracked in
  benchmark_results/gpu_diff and can be regenerated with chicane_column_dump.py (~8 min each).
