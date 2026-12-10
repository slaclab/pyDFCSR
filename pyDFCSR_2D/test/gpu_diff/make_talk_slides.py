"""
Talk for computational physicists (2026-12-10): the DFCSR algorithm. Same template as
make_slides.py (its helpers are reused). Run integrand_layout_figure.py --tau 2, talk_figures.py and
slides_figures.py first. Writes benchmark_results/slides/DFCSR_algorithm_talk.pptx.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# the template: everything of make_slides.py before its first slide (imports, colours, helpers, prs)
_src = open(os.path.join(HERE, 'make_slides.py')).read()
exec(_src.split('\n# 1 ---')[0])

MONO = 'Consolas'

# 1 -------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.25))
bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
textbox(s, 0.8, 1.1, 11.8, 1.8, ['DFCSR: 2D coherent synchrotron radiation', 'from retarded integrals over density functions'],
        size=34, bold=True)
textbox(s, 0.8, 3.0, 11.8, 0.5, ['Band-localised adaptive quadrature, a co-moving density history, GPU and automatic differentiation'],
        size=18, color=MUTED)
callout(s, 0.8, 4.0, 11.8, 2.6, [
    ('Problem: a 2D retarded field integral whose integrand lives on thin moving bands, cancels by a factor of tens to 1000 '
     'and is singular at the observer.', B),
    ('Algorithm: find the bands from the retarded-time condition, put nodes only there, graded in distance from the '
     'observer, with an error-driven refinement and a polar patch at the pole: ~10⁵ evaluations per field point '
     'instead of ~10¹⁰.', B),
    ('Separating discrete structure (numpy) from values (torch) gives a batched GPU code and exact gradients.', B),
], size=18)

# 2 -------------------------------------------------------------------------------- physics
s = prs.slides.add_slide(BLANK)
header(s, 'The physics: CSR in bunch compressors, and why 2D', None, 2)
textbox(s, 0.5, 1.3, 6.3, 5.6, [
    ('An electron bunch on a curved orbit radiates coherently at wavelengths ≳ its length: the field of the tail '
     'catches up with the head across the chord of the bend.', B),
    ('The bunch loses energy with a correlated spread, and the transverse force bends it: emittance growth. In '
     'FEL drivers and FACET-II this limits the compressed beam.', B),
    ('1D models treat the bunch as a line charge. That fails when the beam\'s transverse size or its x–z tilt in '
     'the dispersive section is comparable with the transverse coherence length (σz²R)^1/3.', B),
    ('So the self-consistent 2D field of the beam\'s own (x, z) distribution, over its whole history in the lattice, '
     'is needed, with both the longitudinal and the transverse force.', B),
], size=16)
callout(s, 7.1, 1.4, 5.7, 5.2, [
    ('Where 1D and 2D part', dict(bold=True, size=17)),
    ('4-dipole benchmark chicane (5 GeV, 200 µm → 6 kA): the 2D energy loss is 1.5× the 1D one; 4× in B3–D3, '
     'where the compressed beam is strongly tilted.', B),
    ('FACET-II BC20 (two 10⁶-particle beams): current horns of 0.84 µm FWHM, 66 µm wide, against a coherence '
     'scale of 32 µm: 1D overestimates their wake. Total energy loss of the other beam: 2D −23.8 MeV, 1D −28.6 MeV.', B),
    ('Transverse force: switching it off doubles the 2D emittance growth in the chicane (0.95 vs 0.49 µm).', B),
], size=15)

# 3 -------------------------------------------------------------------------------- density functions
s = prs.slides.add_slide(BLANK)
header(s, 'From point charges to density functions', 'Stupakov & Tang, PRAB 24, 020701 (2021); Stupakov, PRAB 25, 014401 (2022)', 3)
picture(s, 'talk_eq_retarded.png', 0.6, 1.5, w=5.9)
textbox(s, 7.5, 1.5, 5.4, 3.2, [
    ('Point-charge (Liénard–Wiechert) codes: every particle\'s field at every other particle, at retarded times: '
     'O(N²) per step, and noisy.', B),
    ('Here the sources are the smooth density ρ(x, z, t) and velocity field v_x of the beam, stored as a history '
     'of snapshots: the cost does not depend on N.', B),
    ('The field is needed on a wake mesh (~500–2000 points), interpolated to the particles as kicks.', B),
], size=15)
callout(s, 0.6, 5.15, 12.2, 1.8, [
    ('One step of the loop', dict(bold=True, size=15)),
    ('deposit the particles in the beam\'s frame (O(N))  →  smooth, differentiate analytically  →  append to the '
     'history  →  for each mesh point: the retarded integral over (x′, s′) through the history  →  kick the '
     'particles  →  track (Bmad-X)', dict(size=15, font=MONO)),
], size=15)

# 4 -------------------------------------------------------------------------------- why hard
s = prs.slides.add_slide(BLANK)
header(s, 'Why the integral is hard', 'Per field point: a 2D integral over the source plane (x′, s′), through the beam history', 4)
rows = [['property', 'what it means', 'scale'],
        ['Localised on thin, moving bands', 'the source is the beam where the observer\'s past light cone crosses it: '
         'two branches in (x′, s′), each ~σξ wide, one of them curving away by mm', 'σξ ~ 10 µm over L_f = (24R²σz)^1/3 ~ 0.5 m'],
        ['Cancelling', 'the main term G·∂ρ/∂x′ has + and − lobes on the two sides of the beam axis; the physical wake '
         'is their small residual', 'C = Σ|f| / |Σf| = tens to 1000,\nC ≈ 188 σz^2/3 / σξ (µm, R = 1 m)'],
        ['Singular', '1/|r − r′| at the observer (removable in 2D)', 'within ~σξ of the observer'],
        ['Sensitive to consistency', 'any error in ∂ρ/∂x′ that does not integrate to zero across the beam is amplified by C',
         'a hard grid edge clipping 0.3% of the charge: 3% wake error']]
table(s, 0.5, 1.6, 12.3, rows, [3.0, 5.9, 3.4], size=14, row_h=0.85)
callout(s, 0.5, 6.05, 12.3, 0.9, [
    ('A uniform grid fine enough for the bands and the pole needs ~10¹⁰ evaluations per field point; the band-localised '
     'layout needs ~10⁵.', dict(size=16, bold=True)),
], size=16)

# 5 -------------------------------------------------------------------------------- centrepiece
s = prs.slides.add_slide(BLANK)
header(s, 'The integrand in the source plane, and where the nodes go', None, 5)
picture(s, 'integrand_layout_tau2.png', 1.4, 0.95, h=6.45)

# 6 -------------------------------------------------------------------------------- the algorithm
s = prs.slides.add_slide(BLANK)
header(s, 'The algorithm: band-localised adaptive quadrature', 'per field point (s, x) at time t', 6)
code = [
    'regions = layout(s, x)       # s′ intervals and nodes',
    '  near : graded from the observer, 0.25σξ·1.05^k',
    '  far  : uniform; after a bend exit from the causal edge',
    '  extra: previous bend, straight before it, drift',
    'for each s′ column of each region:',
    '  roots = retarded condition (Eq. 4.24), ≤ 2 in x′',
    '          fixed point through the blended frame',
    '  bands = roots ± 10σξ(t_ret) / |J|     (disjoint)',
    '  x′ nodes: xbins per band, then halve cells while',
    '          the trapezoid error > tol · region sum',
    'pole: polar patch (radius ≤ 5σξ), C² taper partition',
    'W, F = Σ over regions of trapezoid sums',
]
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(1.5), Inches(7.2), Inches(5.3))
box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xf6, 0xf6, 0xf4); box.line.fill.background()
box.adjustments[0] = 0.04
textbox(s, 0.7, 1.7, 6.9, 5.0, [(c, dict(size=14, font=MONO, after=4)) for c in code], size=14)
textbox(s, 8.0, 1.5, 4.9, 5.4, [
    ('The structure (nodes, bands) is decided before any integrand value is known, except for the refinement.', B),
    ('Grading in u = s − s′ follows the 1/u decay of the sources; uniform far cells where a tilted beam breaks it.', B),
    ('Validated against brute-force integrals of the same formula: 40 001-node columns, 64× s′ and 8× x′ refinement.', B),
    ('Cost per field point: ~6·10⁴ evaluations + 1.8·10⁴ in the patch (slide 5); 60–130 ms on one CPU core on BC20 states (numba).', B),
    ('Integration by parts along each column removes the cancellation (C → 1–3): a robustness option and a check.', B),
], size=15)

# 7 -------------------------------------------------------------------------------- density history
s = prs.slides.add_slide(BLANK)
header(s, 'The density history in the beam\'s co-moving frame', None, 7)
textbox(s, 0.5, 1.3, 7.0, 5.6, [
    ('Each snapshot is deposited on a fixed grid in the beam\'s own normalised frame, u = (x − x̄(z))/σξ, '
     'w = (z − z̄)/σz (tilt and curvature of the ridge removed), with a cubic B-spline.', B),
    ('Gaussian smoothing by FFT with analytic derivatives: ∂ρ/∂x′, ∂ρ/∂z′, ∂v_x/∂x′ are exact derivatives of the '
     'stored ρ, v_x. That consistency is a numerical requirement here, because the cancellation amplifies any '
     'mismatch by C.', B),
    ('Windows on the charge (rms / quantile / peak / auto) resolve µm current spikes on a long pedestal.', B),
    ('Between snapshots the frame is blended (orientation from blended second moments), not the field: no ghosting '
     'of a tilted ribbon.', B),
    ('The history is a ring buffer, trimmed to the formation-length reach.', B),
], size=15)
callout(s, 7.8, 1.4, 5.0, 5.0, [
    ('What it bought', dict(bold=True, size=17)),
    ('A 4 µm current spike at BC20: a lab-frame rms grid lost 51% of its CSR.', B),
    ('A 2% halo at a hard grid edge: 2% wake error; with the deposit tapered in u: 0.1%.', B),
    ('Cost: one deposit of 10⁶ particles ~0.1 s on the GPU, every step.', B),
], size=15)

# 8 -------------------------------------------------------------------------------- validation
s = prs.slides.add_slide(BLANK)
header(s, 'Validation against steady-state CSR theory', 'Long dipole (R = 10 m, 4 formation lengths), Gaussian beam σz = 50 µm', 8)
picture(s, 'ad_vs_analytic.png', 0.4, 1.4, w=12.5)
textbox(s, 0.5, 5.9, 12.3, 1.3, [
    ('Steady state: ⟨W⟩ = −0.3505 N r_e mc² / (R^2/3 σz^4/3). The 2D code matches it to 0.2% down to σx = 0.32 µm '
     '(σx/σz = 0.006) for a beam that does not expand. An expanding beam loses less through the physical ρ·∇·v term, '
     'which 1D theory lacks.', B),
    ('The gradients reproduce the scaling laws d ln W / d ln σz = −4/3 and d ln W / d ln θ = +2/3 to within 0.9%.', B),
], size=14)

# 9 -------------------------------------------------------------------------------- structure vs values
s = prs.slides.add_slide(BLANK)
header(s, 'Structure vs values: the GPU and differentiable code', 'PyTorch, float64; numpy decides the structure, torch computes the values', 9)
textbox(s, 0.5, 1.4, 6.0, 5.5, [
    ('GPU: every live column of every field point in flat tensors, expanded to nodes in chunks of 2²¹, one compiled '
     'integrand kernel (40× one CPU core); band solve, node construction and refinement selection on the device.', B),
    ('Agreement with the CPU code: 10⁻¹³ per field point; the full BC20 run gives −23.838 MeV on the GPU against '
     '−23.834 MeV with numba.', B),
    ('Differentiable: reverse-mode AD through tracking, deposit (custom B-spline adjoint), history interpolation, '
     'integrand, quadrature sums and kicks, at frozen structure (replayable).', B),
    ('Memory: segment checkpointing, a beam stored every k steps: 10⁶ particles in 9.8 GB.', B),
    ('Inputs are distribution parameters (current profile, chirp, emittance, a neural generator), not particles.', B),
], size=15)
picture(s, 'talk_gpu_times.png', 6.8, 1.45, w=6.2)
picture(s, 'ad_vs_fd.png', 6.8, 4.15, w=6.2)

# 10 -------------------------------------------------------------------------------- open problem
s = prs.slides.add_slide(BLANK)
header(s, 'Open problem: gradients across adaptive structure', None, 10)
picture(s, 'talk_theta_scan.png', 0.4, 1.2, w=7.6)
textbox(s, 8.3, 1.3, 4.6, 5.6, [
    ('The AD gradient is exact for the frozen structure (finite differences with the structure replayed: 5·10⁻⁵).', B),
    ('But the node counts, refinement choices and history thinning change with the parameter. Where the physical '
     'sensitivity is small, the result jumps between structures: here by up to 4% for a 0.5% change of θ.', B),
    ('Where the sensitivity is large (the chicane at full compression) the jumps do not matter.', B),
    ('Directions: structure decisions that vary smoothly (continuous node densities, blended refinement), finer '
     'settings, or smoothing the objective over parameter noise.', B),
], size=15)

# 11 -------------------------------------------------------------------------------- summary
s = prs.slides.add_slide(BLANK)
header(s, 'Summary and outlook', None, 11)
textbox(s, 0.5, 1.4, 12.3, 5.5, [
    ('Retarded integrals over a smooth density history replace point-charge sums: cost independent of N.', B),
    ('The integrand is localised, cancelling and singular. Band-localised adaptive quadrature (retarded-time band '
     'solve, graded s′ regions, error-driven x′ refinement, polar patch) needs ~10⁵ evaluations per field point '
     'instead of ~10¹⁰.', B),
    ('The co-moving density history makes ρ and its derivatives consistent, which the cancellation requires.', B),
    ('Separating structure from values gives a batched GPU code (BC20 with 10⁶ particles in 26 min on one '
     'workstation GPU) and exact gradients at fixed structure.', B),
    ('Next: smooth structure for gradient-based optimisation, the remaining CPU layout logic on the GPU, '
     'multi-GPU runs (NERSC), and the 3D extension.', B),
], size=18)

out = os.path.join(FIG, 'DFCSR_algorithm_talk.pptx')
prs.save(out)
print(out)
