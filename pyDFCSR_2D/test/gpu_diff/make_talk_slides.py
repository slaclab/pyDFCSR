"""
Talk for computational physicists: the DFCSR algorithm, in the SLAC style of the user's progress deck
(its slide masters are the template: the title slide with the logos, and 'Title Only' with the red rule
and the SLAC logo). Run integrand_layout_figure.py --tau 2, causal_edge_figure.py, talk_figures.py and
slides_figures.py first.

    python make_talk_slides.py [template.pptx] [out.pptx]
Default template: ~/Desktop/pyDFCSR_claude/slides/pyDFCSR_progress_2026-11-30.pptx (read only, copied);
default output: ~/Desktop/pyDFCSR_claude/slides/DFCSR_algorithm_talk.pptx.
"""
import os
import shutil
import sys
import tempfile

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'benchmark_results', 'slides')
SLIDES = os.path.expanduser('~/Desktop/pyDFCSR_claude/slides')
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SLIDES, 'pyDFCSR_progress_2026-11-30.pptx')
OUTFILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(SLIDES, 'DFCSR_algorithm_talk.pptx')

# the style of the template deck
FONT = 'Arial'
INK, MUTED = RGBColor(0x22, 0x22, 0x22), RGBColor(0x66, 0x66, 0x66)
RED, PINK, GREY = RGBColor(0xA4, 0x00, 0x1D), RGBColor(0xF5, 0xDD, 0xE1), RGBColor(0xF2, 0xF2, 0xF2)
ROW2 = RGBColor(0xF4, 0xF4, 0xF2)
MONO = 'Consolas'

# the template, emptied of its slides (worked on a copy: the original may be open)
tmp = os.path.join(tempfile.mkdtemp(), 'template.pptx')
shutil.copy(TEMPLATE, tmp)
prs = Presentation(tmp)
sld = prs.slides._sldIdLst
for sid in list(sld):
    prs.part.drop_rel(sid.rId)
    sld.remove(sid)
L_TITLE = prs.slide_masters[1].slide_layouts[0]       # title slide with the logos
L_CONTENT = prs.slide_masters[2].slide_layouts[0]     # 'Title Only' with the red rule and the SLAC logo


def textbox(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras):
        txt, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = ('• ' if o.get('bullet') else '') + txt
        run.font.size = Pt(o.get('size', size))
        run.font.bold = o.get('bold', bold)
        run.font.color.rgb = o.get('color', color)
        run.font.name = o.get('font', FONT)
        para.space_after = Pt(o.get('after', 6))
        if align:
            para.alignment = align
    return tb


def content_slide(title, sub=None, n=None):
    s = prs.slides.add_slide(L_CONTENT)
    s.shapes.title.text = title
    if sub:
        textbox(s, 0.5, 1.22, 12.3, 0.4, [sub], size=16, color=MUTED)
    n = len(prs.slides._sldIdLst)       # numbered by position (the n arguments are only labels)
    textbox(s, 12.3, 7.0, 0.8, 0.4, [str(n)], size=14, color=RGBColor(0, 0, 0), align=PP_ALIGN.RIGHT)
    return s


def picture(slide, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw['width'] = Inches(w)
    if h:
        kw['height'] = Inches(h)
    return slide.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), **kw)


def callout(slide, x, y, w, h, paras, size=16, fill=GREY, line=None):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    if line is None:
        box.line.fill.background()
    else:
        box.line.color.rgb = line
    box.adjustments[0] = 0.06
    box.shadow.inherit = False
    if paras:
        textbox(slide, x + 0.15, y + 0.08, w - 0.3, h - 0.1, paras, size=size)
    return box


def table(slide, x, y, w, rows, col_w, size=13, row_h=0.42):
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
                    run.font.name = FONT
                    run.font.bold = (i == 0)
                    run.font.color.rgb = RGBColor(0xff, 0xff, 0xff) if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = RED if i == 0 else (RGBColor(0xff, 0xff, 0xff) if i % 2 else ROW2)
            c.margin_top = c.margin_bottom = Emu(40000)
    return t


B = dict(bullet=True)

# 1 -------------------------------------------------------------------------------- title
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = 'DFCSR: 2D coherent synchrotron radiation\nfrom retarded density integrals'
for p_ in s.shapes.title.text_frame.paragraphs:
    for r_ in p_.runs:
        r_.font.size = Pt(32)
sub = [ph for ph in s.placeholders if ph.placeholder_format.idx == 1][0]
sub.text = 'Band-localised adaptive quadrature, co-moving density history,\nGPU and automatic differentiation\n\nJingyi Tang, December 2026'
for p_ in sub.text_frame.paragraphs:
    for r_ in p_.runs:
        r_.font.size = Pt(18)
        r_.font.color.rgb = RGBColor(0, 0, 0)
for ph in list(s.placeholders):                     # drop empty placeholders ("click to add text")
    if ph.placeholder_format.idx not in (0, 1) and not ph.text_frame.text.strip():
        ph._element.getparent().remove(ph._element)

# 2 -------------------------------------------------------------------------------- summary
s = content_slide('Summary', None, 2)
callout(s, 0.8, 1.6, 11.8, 3.6, [
    ('Problem: a 2D retarded field integral whose integrand lives on thin moving bands, cancels by a factor of '
     'tens to 1000 and is singular at the observer.', B),
    ('Algorithm: find the bands from the retarded-time condition, put nodes only there, graded in distance from the '
     'observer, with an error-driven refinement and a polar patch at the pole: ~10⁵ evaluations per field point '
     'instead of ~10¹⁰.', B),
    ('Separating discrete structure (numpy) from values (torch) gives a batched GPU code and exact gradients.', B),
], size=18)

# 3 -------------------------------------------------------------------------------- physics
s = content_slide('Why 2D: CSR in bunch compressors', None, 3)
textbox(s, 0.5, 1.5, 6.3, 5.4, [
    ('An electron bunch on a curved orbit radiates coherently at wavelengths ≳ its length: the field of the tail '
     'catches up with the head across the chord of the bend.', B),
    ('The bunch loses energy with a correlated spread, and the transverse force bends it: emittance growth. In '
     'FEL drivers and FACET-II this limits the compressed beam.', B),
    ('1D models treat the bunch as a line charge. That fails when the beam\'s transverse size or its x–z tilt in '
     'the dispersive section is comparable with the transverse coherence length (σz²R)^1/3.', B),
    ('So the self-consistent 2D field of the beam\'s own (x, z) distribution over its history is needed, with both '
     'the longitudinal and the transverse force.', B),
], size=16)
callout(s, 7.1, 1.6, 5.7, 4.9, [
    ('Where 1D and 2D part', dict(bold=True, size=17)),
    ('4-dipole benchmark chicane (5 GeV, 200 µm → 6 kA): the 2D energy loss is 1.5× the 1D one; 4× in B3–D3, '
     'where the compressed beam is strongly tilted.', B),
    ('FACET-II BC20 (two 10⁶-particle beams): current horns of 0.84 µm FWHM, 66 µm wide, against a coherence '
     'scale of 32 µm: 1D overestimates their wake. Total energy loss of the other beam: 2D −23.8 MeV, 1D −28.6 MeV.', B),
    ('Transverse force: switching it off doubles the 2D emittance growth in the chicane (0.95 vs 0.49 µm).', B),
], size=15)

# 4 -------------------------------------------------------------------------------- density functions
s = content_slide('From point charges to density functions',
                  'Stupakov & Tang, PRAB 24, 020701 (2021); Stupakov, PRAB 25, 014401 (2022)', 4)
picture(s, 'talk_eq_retarded.png', 0.6, 1.75, w=5.9)
textbox(s, 7.3, 1.7, 5.6, 3.2, [
    ('Point-charge (Liénard–Wiechert) codes: every particle\'s field at every other particle, at retarded times: '
     'O(N²) per step, and noisy.', B),
    ('Here the sources are the smooth density ρ(x, z, t) and velocity field v_x of the beam, stored as a history '
     'of snapshots: the cost does not depend on N.', B),
    ('The field is needed on a wake mesh (~500–2000 points), interpolated to the particles as kicks.', B),
], size=15)
callout(s, 0.6, 5.3, 12.2, 1.6, [
    ('One step of the loop', dict(bold=True, size=15)),
    ('deposit the particles in the beam\'s frame (O(N))  →  smooth, differentiate analytically  →  append to the '
     'history  →  for each mesh point: the retarded integral over (x′, s′) through the history  →  kick the '
     'particles  →  track (Bmad-X)', dict(size=14, font=MONO)),
], size=15)

# 5 -------------------------------------------------------------------------------- why hard
s = content_slide('Why the integral is hard',
                  'Per field point: a 2D integral over the source plane (x′, s′), through the beam history', 5)
rows = [['property', 'what it means', 'scale'],
        ['Localised on thin, moving bands', 'the source is the beam where the observer\'s past light cone crosses it: '
         'two branches in (x′, s′), each ~σξ wide, one of them curving away by mm', 'σξ ~ 10 µm over L_f = (24R²σz)^1/3 ~ 0.5 m'],
        ['Cancelling', 'the main term G·∂ρ/∂x′ has + and − lobes on the two sides of the beam axis; the physical wake '
         'is their small residual', 'C = Σ|f| / |Σf| = tens to 1000,\nC ≈ 188 σz^2/3 / σξ (µm, R = 1 m)'],
        ['Singular', '1/|r − r′| at the observer (removable in 2D)', 'within ~σξ of the observer'],
        ['Sensitive to consistency', 'any error in ∂ρ/∂x′ that does not integrate to zero across the beam is amplified by C',
         'a hard grid edge clipping 0.3% of the charge: 3% wake error']]
table(s, 0.5, 1.75, 12.3, rows, [3.0, 5.9, 3.4], size=14, row_h=0.82)
callout(s, 0.5, 6.15, 12.3, 0.8, [
    ('A uniform grid fine enough for the bands and the pole needs ~10¹⁰ evaluations per field point; the band-localised '
     'layout needs ~10⁵.', dict(size=16, bold=True)),
], size=16, fill=PINK)

# 6 -------------------------------------------------------------------------------- centrepiece
s = content_slide('The integrand and where the nodes go', None, 6)
picture(s, 'integrand_layout_tau2.png', 1.45, 1.25, h=6.15)

# 7 -------------------------------------------------------------------------------- the algorithm
s = content_slide('Band-localised adaptive quadrature', 'per field point (s, x) at time t', 7)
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
callout(s, 0.5, 1.75, 7.2, 5.1, [], fill=GREY)
textbox(s, 0.7, 1.9, 6.9, 4.9, [(c, dict(size=14, font=MONO, after=4)) for c in code], size=14)
callout(s, 7.85, 1.7, 5.15, 3.15, [], fill=PINK)
picture(s, 'talk_eq_retcond.png', 7.95, 1.78, w=4.95)
textbox(s, 7.9, 4.95, 5.1, 2.3, [
    ('Validated against brute-force integrals of the same formula: 40 001-node columns, 64× s′ and 8× x′ refinement.', B),
    ('Cost per field point: ~6·10⁴ evaluations + 1.8·10⁴ in the patch (slide 6); 60–130 ms on one CPU core (BC20).', B),
    ('Integration by parts along each column removes the cancellation (C → 1–3): a robustness option and a check.', B),
], size=13)

# 8 -------------------------------------------------------------------------------- causal edge
s = content_slide('The causal edge', 'where the retarded source leaves the bunch', 8)
picture(s, 'talk_eq_causal.png', 0.55, 1.75, w=6.3)
textbox(s, 7.2, 1.65, 5.8, 2.3, [
    ('The bunch takes the arc, the field the chord: the source seen at s′ has slipped back by Δ(s′).', B),
    ('Upstream of s′_c it lies behind the bunch tail, where there is no charge: every column is identically zero.', B),
    ('The code finds s′_c with one vectorised band solve on 64 trial s′ (conservative), and starts the far region '
     'there: a fine window of 10σz cells over 1 L_f, then graded.', B),
], size=14)
picture(s, 'causal_edge.png', 1.75, 3.95, w=9.8)

# 9 -------------------------------------------------------------------------------- density history
s = content_slide('The co-moving density history', None, 9)
textbox(s, 0.5, 1.4, 7.6, 2.8, [
    ('Each snapshot is deposited (cubic B-spline) on a fixed grid in the beam\'s own frame: u = (x − x̄(z))/σξ, '
     'w = (z − z̄)/σz, with the tilt and curvature of the ridge removed (a).', B),
    ('FFT Gaussian smoothing with analytic derivatives (b, c): ∂ρ/∂u is the exact derivative of the stored ρ (d), '
     'which the cancellation requires.', B),
    ('Charge windows (rms / quantile / peak / auto) resolve µm spikes; between snapshots the frame is blended, not '
     'the field; the history is trimmed to the formation-length reach.', B),
], size=14)
callout(s, 8.3, 1.45, 4.5, 2.25, [
    ('What it bought', dict(bold=True, size=15)),
    ('8× finer x cells than a lab-aligned grid with the same bins (this tilted beam).', B),
    ('A 4 µm spike at BC20: an rms-window grid lost 51% of its CSR.', B),
    ('A 2% halo at a hard grid edge: 2% wake error; tapered in u: 0.1%.', B),
], size=13)
picture(s, 'density_frame.png', 0.5, 4.2, w=12.3)

# 9b -------------------------------------------------------------------------------- interpolation
s = content_slide('Reading the history', 'the integrand needs ρ, ∂ρ/∂x′, ∂ρ/∂z′, v_x, ∂v_x/∂x′ at (x′, z′, t_ret)', 10)
picture(s, 'talk_eq_interp.png', 0.55, 1.65, w=6.3)
textbox(s, 7.5, 1.7, 5.4, 2.6, [
    ('Blend the frame, not the field: centroids and second moments linearly (tilt τ = cov/var_z), widths '
     'log-linearly; then read both snapshots\' fixed grids at the same (u, w).', B),
    ('Blending τ itself fails across a waist (the orientation passes 90°); blending the full covariance fattens '
     'σξ by a(1 − a)(Δτ)² var_z, 8–10× at high tilt.', B),
    ('All five fields in one pass (4×4 B-spline taps, two snapshots); ~45% of a field point\'s time.', B),
], size=13)
picture(s, 'interp_frame.png', 0.85, 4.35, w=11.6)

# 10 -------------------------------------------------------------------------------- validation
s = content_slide('Validation: steady-state CSR',
                  'Long dipole (R = 10 m, 4 formation lengths), Gaussian beam σz = 50 µm', 10)
picture(s, 'ad_vs_analytic.png', 0.4, 1.7, w=12.5)
textbox(s, 0.5, 6.15, 12.3, 1.2, [
    ('Steady state: ⟨W⟩ = −0.3505 N r_e mc² / (R^2/3 σz^4/3). The 2D code matches it to 0.2% down to σx = 0.32 µm '
     '(σx/σz = 0.006) for a beam that does not expand; an expanding beam loses less through the physical ρ·∇·v term, '
     'which 1D theory lacks. The gradients reproduce d ln W / d ln σz = −4/3 and d ln W / d ln θ = +2/3 to within 0.9%.', {}),
], size=14)

# 10b -------------------------------------------------------------------------------- chicane 1D vs 2D
s = content_slide('Chicane: 1D vs 2D vs 2D without F⊥',
                  'Benchmark chicane: 5 GeV, 1 nC, 200 µm → 20 µm (6 kA); same tracking and 105 kicks in all three', 12)
picture(s, 'talk_chicane_1d2d.png', 0.55, 1.65, w=12.2)
textbox(s, 0.5, 5.3, 6.1, 1.9, [
    ('Energy loss: 2D is 1.5× 1D, mostly in B3–D3 (−2092 vs −1072 keV), where the compressed beam is strongly tilted. '
     'The transverse force changes the 2D energy loss by only 0.4%.', B),
    ('Without F⊥ the slice energy spread is 15× the 1D one and the emittance growth doubles (0.95 µm).', B),
], size=13)
callout(s, 6.8, 5.3, 6.1, 1.5, [
    ('With F⊥: 0.49 µm, within 11% of 1D (0.55 µm). The 2D energy kick contains the potential-energy (compression) '
     'part that the 1D radiative wake lacks; the Coulomb (Talman) part of F⊥ cancels its effect on the emittance '
     '(Li & Derbenev). The Coulomb term alone does it (earlier recipe 2dP: Coulomb term only 0.490 µm, full F⊥ 0.494 µm).', {}),
], size=12.5, fill=PINK)

# 11 -------------------------------------------------------------------------------- structure vs values
s = content_slide('GPU and differentiable code',
                  'PyTorch, float64; numpy decides the structure, torch computes the values', 11)
textbox(s, 0.5, 1.7, 6.0, 5.3, [
    ('GPU: every live column of every field point in flat tensors, expanded to nodes in chunks of 2²¹, one compiled '
     'integrand kernel (40× one CPU core); band solve, node construction and refinement selection on the device.', B),
    ('Agreement with the CPU code: 10⁻¹³ per field point; the full BC20 run gives −23.838 MeV on the GPU against '
     '−23.834 MeV with numba.', B),
    ('Differentiable: reverse-mode AD through tracking, deposit (custom B-spline adjoint), history interpolation, '
     'integrand, quadrature sums and kicks, at frozen structure (replayable).', B),
    ('Memory: segment checkpointing, a beam stored every k steps: 10⁶ particles in 9.8 GB.', B),
    ('Inputs are distribution parameters (current profile, chirp, emittance, a neural generator), not particles.', B),
], size=15)
picture(s, 'talk_gpu_times.png', 6.8, 1.7, w=6.2)
picture(s, 'ad_vs_fd.png', 6.8, 4.35, w=6.2)

# 12 -------------------------------------------------------------------------------- open problem
s = content_slide('Gradients need a resolved quadrature', None, 13)
picture(s, 'talk_theta_scan.png', 0.4, 1.5, w=7.6)
textbox(s, 8.3, 1.45, 4.6, 5.6, [
    ('Coarse layout (60 x′, 100 s′ columns): ⟨ΔE⟩ jumps by up to 8 keV for 0.5% of θ, and the AD slope has the '
     'wrong sign, although AD = finite differences with the structure replayed.', B),
    ('Cause: not the structure decisions (a structure swap keeps the jump) but quadrature aliasing in the drift '
     'after B3: the source strip slides across fixed nodes. 2D D3 energy −13 / −11 / −18 keV, 1D −19.4.', B),
    ('Finer integration (200 x′, 400 s′): smooth, D3 −20.1 / −19.9 / −19.6 keV; AD −8.7·10³ keV/rad = replayed FD '
     'to 10⁻³, within 18% of the free scan (1D −6.0·10³).', B),
    ('Lesson: a gradient needs the quadrature resolved on the scale the parameter moves the source. The coarse '
     'total was off by only 3%.', B),
], size=14)

# 13 -------------------------------------------------------------------------------- summary
s = content_slide('Summary and outlook', None, 13)
callout(s, 0.6, 1.6, 12.1, 5.0, [
    ('Retarded integrals over a smooth density history replace point-charge sums: cost independent of N.', B),
    ('The integrand is localised, cancelling and singular. Band-localised adaptive quadrature (retarded-time band '
     'solve, graded s′ regions from the causal edge, error-driven x′ refinement, polar patch) needs ~10⁵ evaluations '
     'per field point instead of ~10¹⁰.', B),
    ('The co-moving density history makes ρ and its derivatives consistent, which the cancellation requires.', B),
    ('Separating structure from values gives a batched GPU code (BC20 with 10⁶ particles in 26 min on one '
     'workstation GPU) and exact gradients at fixed structure.', B),
    ('Next: an aliasing-robust quadrature in the drifts (gradients need the source resolved as it moves), BC20 '
     'gradients, the remaining CPU layout logic on the GPU, multi-GPU runs (NERSC), and the 3D extension.', B),
], size=18)
textbox(s, 0.6, 6.75, 12, 0.4, [('https://github.com/slaclab/pyDFCSR/tree/gpu_diff', dict(color=RED, size=14))])

prs.save(OUTFILE)
print(OUTFILE)
