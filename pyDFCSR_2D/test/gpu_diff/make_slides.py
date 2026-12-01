"""
Progress slides (2026-11-30): pyDFCSR algorithm updates, GPU and differentiable CSR.
Run slides_figures.py first. Writes benchmark_results/slides/pyDFCSR_progress_2026-11-30.pptx.
"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'benchmark_results', 'slides')
INK, MUTED, BLUE, LIGHT = RGBColor(0x22, 0x22, 0x22), RGBColor(0x66, 0x66, 0x66), RGBColor(0x2a, 0x78, 0xd6), RGBColor(0xee, 0xf4, 0xfc)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def textbox(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=None):
    """paras: list of str or (str, dict(size, bold, color, level, bullet))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras):
        txt, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lvl = o.get('level', 0)
        bullet = o.get('bullet', False)
        run = para.add_run()
        run.text = (('• ' if lvl == 0 else '– ') if bullet else '') + txt
        run.font.size = Pt(o.get('size', size - 2 * lvl))
        run.font.bold = o.get('bold', bold)
        run.font.color.rgb = o.get('color', color)
        run.font.name = o.get('font', 'Calibri')
        para.level = 0
        if lvl:
            para.left_indent = Inches(0.35 * lvl) if hasattr(para, 'left_indent') else None
        para.space_after = Pt(o.get('after', 6))
        if align:
            para.alignment = align
    return tb


def header(slide, title, sub=None, n=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    textbox(slide, 0.5, 0.3, 12.3, 0.7, [title], size=30, bold=True)
    if sub:
        textbox(slide, 0.5, 0.95, 12.3, 0.5, [sub], size=16, color=MUTED)
    if n:
        textbox(slide, 12.3, 7.0, 0.8, 0.4, [str(n)], size=12, color=MUTED, align=PP_ALIGN.RIGHT)


def picture(slide, name, x, y, w=None, h=None):
    kw = {}
    if w: kw['width'] = Inches(w)
    if h: kw['height'] = Inches(h)
    return slide.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), **kw)


def callout(slide, x, y, w, h, paras, size=15):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.fill.background()
    box.adjustments[0] = 0.08
    textbox(slide, x + 0.15, y + 0.08, w - 0.3, h - 0.1, paras, size=size)


def table(slide, x, y, w, rows, col_w, size=13, header_fill=BLUE, row_h=0.42):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = v
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
                    run.font.name = 'Calibri'
                    run.font.bold = (i == 0)
                    run.font.color.rgb = RGBColor(0xff, 0xff, 0xff) if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (RGBColor(0xff, 0xff, 0xff) if i % 2 else RGBColor(0xf4, 0xf4, 0xf2))
            c.margin_top = c.margin_bottom = Emu(40000)
    return t


B = dict(bullet=True)
B1 = dict(bullet=True, level=1)

# 1 -------------------------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.25))
bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
textbox(s, 0.8, 1.2, 11.8, 1.6, ['pyDFCSR: algorithm updates,', 'GPU acceleration and differentiable CSR'], size=38, bold=True)
textbox(s, 0.8, 2.9, 11.8, 0.5, ['Progress report, 30 November 2026'], size=18, color=MUTED)
callout(s, 0.8, 3.8, 11.8, 3.0, [
    ('Algorithm: density in the beam’s own frame, integration nodes on the retarded bands with error-based refinement, '
     'all causal source regions. BC20 converged (n_fl 1 vs 6: 0.9%) and 2.3× faster.', B),
    ('GPU (PyTorch): full FACET-II BC20, 1e6 particles, in 44 min on one workstation GPU, against 2.6 h on 6 CPU ranks, '
     'same answer (−23.838 vs −23.834 MeV).', B),
    ('Differentiable: exact gradients of full 2D and 1D CSR runs with respect to lattice and beam-distribution '
     'parameters. They agree with finite differences (≤ 5e-5) and with analytic CSR theory (≤ 1%).', B),
], size=18)

# 2 -------------------------------------------------------------------------------- algorithm table
s = prs.slides.add_slide(BLANK)
header(s, 'Algorithm updates', 'What changed in DFCSR 2D (docs/DFCSR_2D_methods.md)', 2)
rows = [['Problem', 'Update', 'Effect'],
        ['A lab-frame rms grid smears µm current spikes',
         'Deposit in the beam’s own co-moving frame (cubic B-spline); charge windows: quantile / peak / auto',
         'BC20 spike: the rms grid lost 51% of the CSR'],
        ['The integrand lives in thin retarded bands; uniform x′ nodes alias µm horns',
         'Nodes placed on the two retarded bands (Eq. 4.24); x′ refinement from the trapezoid error estimate (T_n vs T_2n)',
         '100 nodes = 1600 uniform to 0.1%; 2.3× faster BC20'],
        ['Sources outside the integration window were dropped',
         'Causal source regions: previous bend, straight before a bend, drift after a bend, straight prehistory before the lattice',
         'n_fl 1→6 sensitivity 11.8% → 0.9%; first-bend wake vs 1D 70% → 7% off'],
        ['A hard grid edge is amplified by the ±∂ρ/∂x cancellation of the integrand',
         'Smooth taper of the deposit before the grid edge',
         'Wake error from a 2% halo: 2% → 0.1%'],
        ['Kicks wasted in quiet drifts',
         'A 1D CSR pre-pass places the 2D kicks where the CSR is',
         'BC20: 440 → 220 kicks, same accuracy'],
        ['Python-level overhead in the inner loop',
         'Integrand fused into one numba kernel; MPI transport fixed (libfabric tcp)',
         'Per wake point 110 → 80 ms; 3 ranks 48 → 31 s']]
table(s, 0.5, 1.6, 12.3, rows, [3.5, 5.3, 3.5], size=13, row_h=0.72)
textbox(s, 0.5, 6.85, 12.3, 0.4, ['Also: legacy deposits and layouts removed (one code path, every option documented in params.py).'], size=13, color=MUTED)

# 3 -------------------------------------------------------------------------------- algorithm figure
s = prs.slides.add_slide(BLANK)
header(s, 'Algorithm updates: speed and convergence', None, 3)
picture(s, 'algo_speed_convergence.png', 0.4, 1.1, w=12.5)
callout(s, 0.5, 5.75, 12.3, 1.2, [
    ('FACET-II BC20 (Indranil’s 1e6-particle beam): FL 1 −23.83 MeV, FL 6 −24.04 MeV (0.9%), in 2.6 h (6 CPU ranks). '
     '1D gives −28.6 MeV; the difference is the 2D physics of the tilted, compressed beam.', {}),
], size=15)

# 4 -------------------------------------------------------------------------------- GPU
s = prs.slides.add_slide(BLANK)
header(s, 'GPU implementation (PyTorch)', 'Branch gpu_diff, docs/progress_gpu.md', 4)
textbox(s, 0.5, 1.45, 6.2, 2.6, [
    ('Same physics code on CPU and CUDA, float64 throughout (the ±∂ρ/∂x cancellation needs it)', B),
    ('numpy decides the structure (node layout, frames); torch evaluates every wake-mesh point in one batched pass', B),
    ('On the GPU: compiled integrand (40× one CPU core), retarded-band solve, near-region node placement, '
     'particle deposit, kick lookup', B),
], size=15)
textbox(s, 6.9, 1.45, 6.0, 2.6, [
    ('Agreement with the CPU code: 1e-13 per wake; full BC20 −23.838 vs −23.834 MeV', B),
    ('Bit-reproducible runs (deterministic kernels, +4.5% time)', B),
    ('Workstation card: RTX 5000 Ada, fp64 only 0.9 TFLOP/s; an A100 / H100 has ~10–70× the fp64 rate', B),
], size=15)
picture(s, 'gpu_times.png', 1.3, 3.4, w=10.6)
textbox(s, 0.5, 7.02, 11.5, 0.4, ['Hatched: estimates. 30 min from the profiled first 20 m of BC20 (1066 → 702 s after moving the '
                                 'deposit and the kick to the GPU); A100/H100 from the fp64 rate and the per-kick split.'],
        size=10, color=MUTED)

# 5 -------------------------------------------------------------------------------- differentiable
s = prs.slides.add_slide(BLANK)
header(s, 'Differentiable simulation', 'Gradients of a whole CSR run with respect to its inputs', 5)
# chain diagram
labels = ['parameters p\n(bend angles, K1, K2,\nchirp, current profile,\nbunch length, emittance)', 'beam(p)\n1e5–1e6\nparticles',
          'track → deposit →\nCSR wake → kick\n(× 300–1800 steps)', 'loss L\n(energy loss,\nemittance, current)']
x0, y0, wbox, hbox, gap = 0.5, 1.6, 2.75, 1.45, 0.45
for i, lab in enumerate(labels):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x0 + i * (wbox + gap)), Inches(y0), Inches(wbox), Inches(hbox))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT if i % 3 else RGBColor(0xd6, 0xe6, 0xfa)
    box.line.color.rgb = BLUE
    tf = box.text_frame; tf.word_wrap = True
    for k, line in enumerate(lab.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = line; r.font.size = Pt(14 if k == 0 else 12); r.font.bold = (k == 0)
        r.font.color.rgb = INK; p.alignment = PP_ALIGN.CENTER
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x0 + i * (wbox + gap) + wbox + 0.05), Inches(y0 + 0.55),
                                Inches(gap - 0.1), Inches(0.35))
        ar.fill.solid(); ar.fill.fore_color.rgb = BLUE; ar.line.fill.background()
back = s.shapes.add_shape(MSO_SHAPE.LEFT_ARROW, Inches(x0 + 0.5), Inches(y0 + hbox + 0.15), Inches(4 * wbox + 3 * gap - 1.0), Inches(0.35))
back.fill.solid(); back.fill.fore_color.rgb = RGBColor(0xeb, 0x68, 0x34); back.line.fill.background()
textbox(s, 3.2, y0 + hbox + 0.5, 7.5, 0.4, ['backward pass (reverse-mode AD): dL/dp for all parameters at once'], size=14,
        color=RGBColor(0xb0, 0x45, 0x1a), bold=True, align=PP_ALIGN.CENTER)
textbox(s, 0.5, 4.15, 6.3, 3.0, [
    ('What: automatic differentiation applies the chain rule through every operation of the run. '
     'The cost is ~1–3 forward runs, however many parameters (finite differences: 2 runs per parameter).', B),
    ('Why: optimize lattice and beam by gradient descent instead of scans; inverse problems (reconstruct the current '
     'profile / phase space from measurements); sensitivities and jitter tolerances.', B),
], size=15)
textbox(s, 7.0, 4.15, 5.9, 3.0, [
    ('How in pyDFCSR: numpy fixes the discrete choices (nodes, frames, mesh), torch differentiates the values. The result is the '
     'exact gradient of the simulation at fixed discretization.', B),
    ('Inputs are distribution parameters (or a neural-net beam generator), not single particles: smooth and well-posed.', B),
    ('Memory: segment checkpointing, BC20 85 GB → ~10–14 GB (projected); 1e6-particle chicane gradient in 9.8 GB.', B),
], size=15)

# 6 -------------------------------------------------------------------------------- AD vs FD
s = prs.slides.add_slide(BLANK)
header(s, 'Test 1: autodiff vs finite differences', 'Is the gradient the true derivative of what the code computes?', 6)
picture(s, 'ad_vs_fd.png', 0.3, 1.45, w=8.6)
textbox(s, 9.0, 1.6, 4.0, 5.4, [
    ('Central differences ±h of full runs, with the structure (nodes, frames, mesh) replayed: '
     'the same function AD differentiates.', B),
    ('All cases agree to 1e-7 – 5e-5, limited by the finite-difference step: the kick lookup is piecewise bilinear, '
     'so FD converges only linearly in h.', B),
    ('Free structure (each run re-decides its nodes) vs AD: 0.5–0.7% on the dipole. The frozen-structure terms are small.', B),
    ('Cases: 20k-particle test lattices (D, Q, B, S), the 4-dipole chicane, the dipole of the next slides.', B),
], size=15)

# 7 -------------------------------------------------------------------------------- AD vs analytic: case and theory
s = prs.slides.add_slide(BLANK)
header(s, 'Test 2: gradients vs analytic CSR theory: the case', 'A reference that does not come from the code', 7)
textbox(s, 0.5, 1.5, 6.0, 5.5, [
    ('Case', dict(bold=True, size=18)),
    ('One sector dipole, R = 10 m, L = 2 m, after a 0.2 m drift (+ 2 m of straight history)', B),
    ('Formation length L_f = (24 R² σz)^1/3 = 0.49 m, so L = 4.1 L_f: steady state at the exit', B),
    ('Gaussian beam: σz = 50 µm, σx = 10 µm, 0.1 nC, 5 GeV (low charge: the beam barely changes, R56 effects < 1% of σz)', B),
    ('Observable: mean CSR wake ⟨W⟩ at the bend exit', B),
    ('Parameters: bunch length σz, bend angle θ (L fixed, so R = L/θ), beam width σx', B),
    ('Each slope three ways: autodiff, a ±5% scan of independent runs, theory', B),
], size=15)
callout(s, 6.8, 1.5, 6.0, 5.4, [
    ('Theory: steady-state 1D CSR', dict(bold=True, size=18)),
    ('(Derbenev et al. 1995; Saldin et al. 1997), valid for L ≫ L_f, γ ≫ (R/σz)^(1/3) = 58, '
     'σx ≪ σz (R/σz)^(1/3) = 2.9 mm', dict(size=13, color=MUTED)),
], size=15)
picture(s, 'theory_eqs.png', 7.2, 2.5, w=5.2)

# 8 -------------------------------------------------------------------------------- AD vs analytic: result
s = prs.slides.add_slide(BLANK)
header(s, 'Test 2: gradients vs analytic CSR theory: result', None, 8)
picture(s, 'ad_vs_analytic.png', 0.4, 1.05, w=12.5)
rows = [['d ln⟨W⟩/d ln p', '2D autodiff', '2D scan of runs', '1D autodiff', 'theory'],
        ['σz', '−1.3405', '−1.3334', '−1.3232', '−1.3333'],
        ['θ', '+0.6729', '+0.6769', '+0.6664', '+0.6667'],
        ['σx', '+0.016', '+0.017', '−0.002', '0']]
table(s, 0.5, 5.6, 6.6, rows, [1.6, 1.25, 1.45, 1.2, 1.1], size=13, row_h=0.36)
textbox(s, 7.4, 5.55, 5.6, 1.8, [
    ('Gradients agree with theory to ≤ 0.9% (2D) and ≤ 0.8% (1D); the 2D forward wake is 0.987× the analytic value.', B),
    ('Thin beams: an expanding beam (dispersion acting on its energy spread) loses less energy, through the physical '
     'ρ·div v term that 1D theory lacks. Without expansion 2D matches theory to 0.2% down to σx = 0.32 µm.', B),
], size=14)

# 9 -------------------------------------------------------------------------------- cost & next
s = prs.slides.add_slide(BLANK)
header(s, 'Run times and next steps', 'Measured on the RTX 5000 Ada workstation unless marked', 9)
rows = [['Run', 'Forward', 'Gradient (all parameters)'],
        ['4-dipole chicane, 1e6 particles, 105 kicks', '315 s', '+192 s, 9.8 GB (θ, chirp, length, 9 profile knots)'],
        ['Chicane, 20k particles (Mac CPU → GPU)', '481 s → 99 s', '2858 s → 227 s'],
        ['FACET-II BC20, 1e6 particles, 315 kicks', '44 min (Mac, 6 ranks: 2.6 h)', '—'],
        ['BC20, estimates', '~30 min; 1 × H100 ~17 min; 4–8 GPUs ~10 min', '2e5 particles: ~1 h'],
        ['Dipole check, 20k particles', '11 s', '22 s (was 133 s before the gather fix)']]
table(s, 0.5, 1.55, 12.3, rows, [4.4, 3.9, 4.0], size=14, row_h=0.5)
textbox(s, 0.5, 4.75, 12.3, 2.5, [
    ('Done since the tests above', dict(bold=True, size=17)),
    ('Backward pass 2× the forward pass (was 15×): gathers from few-row tables get a fast, deterministic backward', B),
    ('Chicane 1D vs 2D gradient: the 4.5× gap appears only near full compression; without compression they agree to 8%', B),
    ('Next', dict(bold=True, size=17)),
    ('Smooth the 2D structure decisions: on the coarse chicane ⟨ΔE⟩ jumps by up to 4% between θ values 0.5% apart, '
     'which hides small gradients', B),
    ('NERSC Perlmutter (A100): BC20 gradients, a first optimization / current-profile reconstruction', B),
], size=16)

out = os.path.join(FIG, 'pyDFCSR_progress_2026-11-30.pptx')
prs.save(out)
print(out)
