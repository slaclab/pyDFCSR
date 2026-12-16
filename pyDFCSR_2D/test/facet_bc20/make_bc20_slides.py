"""
Slides: 2D vs 1D CSR on FACET-II BC20 (Sergei's beam) and on the 4-dipole benchmark chicane, chirp scans, and the
Talman cancellation (a single-dipole study and its analytic check). progress_facet_bc20.md 12-14.

    python make_bc20_slides.py [template.pptx] [out.pptx]
Default template ~/Desktop/pyDFCSR_claude/slides/DFCSR_algorithm_talk.pptx (copied, not modified), output
~/Desktop/pyDFCSR_claude/slides/BC20_chicane_2D_vs_1D.pptx.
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
RES = os.path.join(HERE, '..', 'benchmark_results')
BC = os.path.join(RES, 'facet_bc20')
CH = os.path.join(RES, 'chicane_scan')
DP = os.path.join(RES, 'dipole_study')
SLIDES = os.path.expanduser('~/Desktop/pyDFCSR_claude/slides')
TEMPLATE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SLIDES, 'DFCSR_algorithm_talk.pptx')
OUTFILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(SLIDES, 'BC20_chicane_2D_vs_1D.pptx')

FONT = 'Arial'
INK, MUTED = RGBColor(0x22, 0x22, 0x22), RGBColor(0x66, 0x66, 0x66)
RED, GREY, ROW2 = RGBColor(0xA4, 0x00, 0x1D), RGBColor(0xF2, 0xF2, 0xF2), RGBColor(0xF4, 0xF4, 0xF2)

tmp = os.path.join(tempfile.mkdtemp(), 'template.pptx')
shutil.copy(TEMPLATE, tmp)
prs = Presentation(tmp)
sld = prs.slides._sldIdLst
for sid in list(sld):
    prs.part.drop_rel(sid.rId)
    sld.remove(sid)
L_TITLE = prs.slide_masters[1].slide_layouts[0]
L_CONTENT = prs.slide_masters[2].slide_layouts[0]
B = dict(bullet=True)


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
        run.font.name = FONT
        para.space_after = Pt(o.get('after', 5))
        if align:
            para.alignment = align
    return tb


def content_slide(title, sub=None):
    s = prs.slides.add_slide(L_CONTENT)
    s.shapes.title.text = title
    if sub:
        textbox(s, 0.5, 1.22, 12.3, 0.4, [sub], size=15, color=MUTED)
    n = len(prs.slides._sldIdLst)
    textbox(s, 12.3, 7.0, 0.8, 0.4, [str(n)], size=14, color=RGBColor(0, 0, 0), align=PP_ALIGN.RIGHT)
    return s


def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w:
        kw['width'] = Inches(w)
    if h:
        kw['height'] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def callout(slide, x, y, w, h, paras, size=14, fill=GREY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.fill.background()
    box.adjustments[0] = 0.05
    box.shadow.inherit = False
    textbox(slide, x + 0.12, y + 0.06, w - 0.24, h - 0.1, paras, size=size)
    return box


def table(slide, x, y, w, rows, col_w, size=12, row_h=0.36):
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
            c.margin_top = c.margin_bottom = Emu(30000)
    return t


def model_table(slide, x, y, w, rows, col_w, kinds, size=12, row_h=0.4, bold_col=None, total_row=False):
    """A table with 1D model columns light blue and 2D ones light red (kinds: per column '', 'g', 'b', 'r')."""
    t = table(slide, x, y, w, rows, col_w, size=size, row_h=row_h)
    BLUE, BLUEH = RGBColor(0xE3, 0xEE, 0xFA), RGBColor(0x2A, 0x78, 0xD6)
    PINK, PINKH = RGBColor(0xF9, 0xE1, 0xE4), RGBColor(0xA4, 0x00, 0x1D)
    for j, k in enumerate(kinds):
        if not k:
            continue
        for i in range(len(rows)):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = ({'b': BLUEH, 'r': PINKH, 'g': RGBColor(0x66, 0x66, 0x66)}[k] if i == 0 else
                                     {'b': BLUE, 'r': PINK, 'g': GREY}[k])
            if i > 0 and (j == bold_col or (total_row and i == len(rows) - 1)):
                for p in c.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.bold = True
    if total_row:
        for p in t.cell(len(rows) - 1, 0).text_frame.paragraphs:
            for run in p.runs:
                run.font.bold = True
    return t


# 1 ------------------------------------------------------------------------------------------------ title
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = '2D vs 1D CSR in FACET-II BC20\nand a 4-dipole chicane'
for p_ in s.shapes.title.text_frame.paragraphs:
    for r_ in p_.runs:
        r_.font.size = Pt(32)
sub = [ph for ph in s.placeholders if ph.placeholder_format.idx == 1][0]
sub.text = ('Converged pyDFCSR runs on the GPU, chirp scans, predicted measurements,\n'
            'and what the transverse force does (Talman cancellation)\n\nJingyi Tang, December 2026')
for p_ in sub.text_frame.paragraphs:
    for r_ in p_.runs:
        r_.font.size = Pt(18)
        r_.font.color.rgb = RGBColor(0, 0, 0)
for ph in list(s.placeholders):
    if ph.placeholder_format.idx not in (0, 1) and not ph.text_frame.text.strip():
        ph._element.getparent().remove(ph._element)

# 2 ------------------------------------------------------------------------------------------------ summary
s = content_slide('Summary')
callout(s, 0.6, 1.5, 12.1, 5.3, [
    ('BC20 on Sergei\'s beam (E320_17418, 1.6 nC, 10 GeV): a one-knob convergence study → final 2D recipe; 2D loses '
     '−8.79 MeV vs 1D −7.28 (Tao 1D −7.64) at the nominal chirp', B),
    ('Chirp scan f = 0.90…1.10: 2D loses 15–35% more energy than 1D at every chirp (the excess is in B2RE, where the '
     'beam is tilted); 1D overestimates the CSR emittance growth ~2×', B),
    ('The transverse force barely changes the energy (≤ 5%) but halves the emittance growth and the centroid kick: '
     '2D without it ≈ 1D in emittance', B),
    ('Measurable: projected εx at the IP (2D 33 vs 1D 50 µm at f = 1), the ENDBC20 centroid angle from 4 BPMs; '
     'BPM Δx/η is not an energy measurement here (R16 ≈ 0)', B),
    ('4-dipole chicane, f = 0.80…1.15: the same picture — 2D 1.5–1.6× the 1D loss on the long bunch (B2, B3, D3), '
     'transverse force reduces the growth near maximum compression (19.7 vs 1D 24.4 vs no-T 32.4 µm)', B),
    ('Single dipole: the transverse force ADDS emittance growth and an outward centroid kick — Talman\'s '
     'centrifugal force, which cancels only through an achromat; the code matches Stupakov\'s steady-state formula '
     'to < 1% (force) and 1–6% (centroid kick)', B),
], size=16)

# 3 ------------------------------------------------------------------------------------------------ BC20 setup + convergence
s = content_slide('BC20: setup and convergence study',
                  'One knob at a time from the November recipe; 1M particles (upsampled from Sergei\'s 20k); Perlmutter A100s')
table(s, 0.5, 1.75, 7.6, [
    ['knob', 'tested', 'effect', 'final'],
    ['frame', 'peak / quantile', 'drift after B2RE −16% (pedestal)', 'quantile'],
    ['z bins (quantile)', '300…2400', '1200 = 2400 to 0.05%', '1200'],
    ['x bins', '100…400', '≤ 1.2% per segment', '0.1σ cell'],
    ['x smoothing', '0.2 → 0.0125σ', '<0.1σ noise-dominated', '0.1σ (±4.5% drift)'],
    ['z smoothing cap', '0.1 → 0.0125 FWHM', '0.025 rough long bunch', '0.05'],
    ['x window', '5 → 15σ', 'B2RE +6% to 11σ', '±11σ, 220 x′'],
    ['wake mesh', '12×40 → 80×320', '24×80 = 40×160 (0.3%)', '40×160 (smooth)'],
    ['kicks', 'tol, exit spacing', 'exit 10 cm → 5 cm: drift +4%', 'tol 0.005, 5 cm'],
    ['integration', 'x′, s′, grades, n_fl', '≤ 0.2% after Q2ER', 'defaults'],
    ['particles', '500k…4M', '±1.3% drift, no trend', '1M'],
], [1.6, 1.7, 2.6, 1.7], size=11, row_h=0.4)
callout(s, 8.4, 1.75, 4.4, 4.4, [
    ('Final 2D recipe C3_m40', dict(bold=True)),
    ('quantile frame, 1200 z bins, z smoothing 26 bins capped 0.05 FWHM', B),
    ('±11σ x window (220 bins), 220 x′ nodes', B),
    ('mesh 40×160 on 1%/0.1% quantiles', B),
    ('292 kicks (csr1d placement, 5 cm after exits), prehistory 45 m', B),
    ('75 min per run on one A100', B),
    ('Result, nominal chirp: −8.79 MeV, εnx 14.7 / 9.2 µm (1st / 3rd order)', dict(bold=True)),
], size=13)
textbox(s, 0.5, 6.35, 12.3, 0.6, ['Converged to ~1% in the total and per segment, except the x smoothing (drift after B2RE ±4.5%) and '
                                    'the segment before Q2ER (±0.03 MeV, cancellation-dominated).'], size=13, color=MUTED)

# 4 ------------------------------------------------------------------------------------------------ BC20 wakes
s = content_slide('BC20: converged 2D vs 1D projected wakes', 'Nominal chirp; 1D with the same z smoothing as 2D')
picture(s, os.path.join(BC, 'bc20_wake_zproj_2d_vs_1d_C3_m40_d1_g.png'), 0.4, 1.65, w=12.5)
textbox(s, 0.5, 6.75, 12.3, 0.5, ['2D ≫ 1D in B3LE/B3RE and B2RE (tilted, dispersed beam); opposite signs in the drift after B2RE '
                                    '(pedestal radiation reaching the spike); B1RE similar.'], size=13, color=MUTED)

# 5 ------------------------------------------------------------------------------------------------ 1D vs Tao note
s = content_slide('Note: pyDFCSR 1D vs Sergei\'s Tao 1D CSR', 'Same physics model (Saldin cases A/B in bends, Stupakov C/D after); the parameters differ')
table(s, 0.5, 1.7, 12.3, [
    ['', 'Sergei\'s Tao run (S2E)', 'Tao, our check', 'pyDFCSR 1D (this study)'],
    ['particles', '20k', '20k (same beam)', '1M, upsampled from the 20k'],
    ['binning', 'n_bin 128 (extent: max−min z), 1.7 µm at the end', 'n_bin 1024 (0.2 µm, converged)', 'peak mode, 20 bins/FWHM; bins ≤ σ_smooth/4'],
    ['smoothing', 'particle_bin_span 2 (CIC), none else', 'same', 'Gaussian, 26/1200 of the quantile window, ≤ 0.05 FWHM (= 2D)'],
    ['dλ/ds, kernel', 'bin-edge difference, rectangle sum', 'same', 'central difference; u^(−1/3) product-integrated'],
    ['tracking step', 'ds_track_step 5 cm', 'same', 'auto steps, 292 kicks (csr1d placement)'],
    ['sextupoles', '1 step (Bmad default)', '5 mm steps', '5 mm steps'],
    ['other effects', 'ISR, slice SC, wakes on', 'CSR only', 'CSR only'],
    ['⟨ΔE⟩ in BC20', '−6.39 MeV', '−7.64 MeV', '−7.28 MeV (2D: −8.79)'],
], [1.7, 3.5, 2.7, 4.4], size=12, row_h=0.47)
textbox(s, 0.5, 6.15, 12.3, 0.9, [
    ('Sergei\'s −6.39 MeV is under-resolved (n_bin 128); refined, Tao and pyDFCSR 1D agree to 1–5% per segment after Q2ER '
     'at every chirp. Remaining 0.17 MeV before Q2ER (Tao −0.71, pyDFCSR −0.54) not explained (§7e).', B),
    ('The 20k beam\'s shot noise biases the 1D loss upward on fine bins (quadratic in λ): the 1M beam with 2D-matched '
     'smoothing gives smooth wakes; energies move ≤ 0.4%.', B)], size=13)

# 5b ----------------------------------------------------------------------------------------------- nominal-case table
s = content_slide('BC20 nominal case: transverse-force cancellation',
                  'At ENDBC20 (IP: tracked on with Tao, no collective effects); every run vs CSR off on the same particles')
rows = [
    ['', 'CSR off', '1D (pyDFCSR)', 'Tao 1D', '2D, no transverse force', '2D'],
    ['⟨ΔE⟩ [MeV]', '0', '−7.28', '−7.65', '−8.70', '−8.79'],
    ['εnx projected [µm]', '34.2', '42.5', '42.3', '42.0', '30.6'],
    ['εnx, 1st-order η removed [µm]', '14.9', '20.7', '20.7', '20.6', '14.7'],
    ['εnx, 3rd-order η removed [µm]', '7.2', '12.0', '11.9', '11.2', '9.2'],
    ['peak-slice εnx [µm]', '7.6', '13.0', '11.4', '10.7', '7.7'],
    ['centroid Δx at ENDBC20 [µm]', '0', '−13.5', '−16.2', '−22.7', '−11.7'],
    ['centroid Δx′ at ENDBC20 [µrad]', '0', '−13.7', '−15.1', '−20.1', '−12.2'],
    ['εnx projected at the IP (IPWS1) [µm]', '21.8', '50.0', '—', '50.2', '33.1'],
]
t = table(s, 0.4, 1.7, 12.5, rows, [3.7, 1.5, 1.75, 1.5, 2.3, 1.75], size=13, row_h=0.47)
BLUE, BLUEH = RGBColor(0xE3, 0xEE, 0xFA), RGBColor(0x2A, 0x78, 0xD6)
PINK, PINKH = RGBColor(0xF9, 0xE1, 0xE4), RGBColor(0xA4, 0x00, 0x1D)
for j, (col, head) in ((2, (BLUE, BLUEH)), (3, (BLUE, BLUEH)), (4, (PINK, PINKH)), (5, (PINK, PINKH))):
    for i in range(len(rows)):
        c = t.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = head if i == 0 else col
        if j == 5 and i > 0:
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.bold = True
for i in range(len(rows)):                          # CSR off: grey header
    if i == 0:
        t.cell(0, 1).fill.solid()
        t.cell(0, 1).fill.fore_color.rgb = RGBColor(0x66, 0x66, 0x66)
callout(s, 0.4, 6.05, 12.5, 0.95, [
    ('Without F⊥, 2D ≈ 1D in every transverse quantity, although its energy loss is 20% larger. Adding F⊥ leaves the energy '
     '(1%) but removes 40–100% of the CSR emittance growth and centroid kick (projected: more than all of it — 2D ends '
     'below CSR off). The x-dependent kinetic-energy kick and the transverse force cancel through the achromat '
     '(Lee / Li–Derbenev); a 1D code has neither, so it lands next to the "2D, no transverse force" column.', dict(size=12.5))], size=12.5)

# 5c ----------------------------------------------------------------------------------------------- BC20 per element
s = content_slide('BC20 nominal case: energy change per element',
                  'CSR mean energy change [MeV] collected in each bend and in each section between bends (f = 1.00)')
rows = [
    ['section', 's [m]', '1D (pyDFCSR)', 'Tao 1D', '2D, no F⊥', '2D'],
    ['B1LE', '0.00 – 1.06', '−0.003', '−0.021', '−0.010', '−0.010'],
    ['drifts, quads (D1…DXC1B)', '1.06 – 10.41', '−0.132', '−0.140', '−0.037', '−0.037'],
    ['B2LE', '10.41 – 12.24', '−0.031', '−0.049', '−0.028', '−0.028'],
    ['drifts, quads, sextupoles (D3E…D7E1)', '12.24 – 23.62', '−0.193', '−0.203', '−0.236', '−0.236'],
    ['B3LE', '23.62 – 24.15', '0.000', '−0.008', '−0.051', '−0.051'],
    ['drift (D8E)', '24.15 – 24.94', '−0.004', '−0.010', '−0.052', '−0.052'],
    ['B3RE', '24.94 – 25.47', '0.000', '−0.018', '−0.058', '−0.059'],
    ['drifts, quads, sextupoles, Q2ER (D7E2…D3E)', '25.47 – 36.84', '−0.175', '−0.267', '−0.290', '−0.291'],
    ['B2RE (spike forms)', '36.84 – 38.67', '−0.812', '−0.848', '−1.952', '−1.933'],
    ['drift + wiggler (DTCWIG…D1ET2B)', '38.67 – 48.02', '−2.246', '−2.234', '−2.046', '−2.004'],
    ['B1RE', '48.02 – 49.08', '−3.683', '−3.846', '−3.938', '−4.089'],
    ['total', '0 – 49.08', '−7.281', '−7.645', '−8.700', '−8.789'],
]
model_table(s, 0.5, 1.7, 9.0, rows, [3.55, 1.45, 1.1, 0.95, 1.0, 0.95], ['', '', 'b', 'b', 'r', 'r'], size=11,
            row_h=0.37, bold_col=5, total_row=True)
textbox(s, 9.75, 1.75, 3.35, 5.3, [
    ('B2RE: 2D 2.4× the 1D loss — the tilted, dispersed beam where the spike forms', B),
    ('B3LE, B3RE and the drift between: 1D ≈ 0, 2D −0.16 MeV (long tilted bunch)', B),
    ('drift + wiggler: 2D 10% below 1D', B),
    ('B1RE: 2D 11% above 1D', B),
    ('F⊥ changes no section by more than 4% (B1RE)', B),
    ('Tao and pyDFCSR 1D agree to 1–5% from B2RE on; before Q2ER Tao loses 0.17 MeV more (§7e, open)',
     dict(bullet=True, color=MUTED))], size=12.5)

# 6 ------------------------------------------------------------------------------------------------ BC20 scan energies
s = content_slide('BC20 chirp scan: energy loss and emittance',
                  'Linear chirp scaled by f (h₀ = 78.0 m⁻¹); each run vs its own CSR-off run (same particles)')
picture(s, os.path.join(BC, 'scan_chirp.png'), 0.15, 1.65, h=5.2)
rows = [
    ['', '⟨ΔE⟩ [MeV]', '', '', '', 'εnx projected [µm]', '', '', '', ''],
    ['f', '1D', 'Tao', 'no F⊥', '2D', 'off', '1D', 'Tao', 'no F⊥', '2D'],
    ['0.90', '−1.78', '−2.14', '−2.41', '−2.37', '27.7', '21.6', '22.5', '20.2', '24.4'],
    ['0.95', '−3.53', '−3.80', '−4.79', '−4.57', '30.9', '24.5', '25.4', '23.3', '26.3'],
    ['0.98', '−7.07', '−7.29', '−8.15', '−8.14', '32.9', '36.9', '36.7', '36.1', '26.1'],
    ['1.00', '−7.28', '−7.65', '−8.70', '−8.79', '34.2', '42.5', '42.3', '42.0', '30.6'],
    ['1.02', '−7.67', '−8.10', '−9.14', '−9.21', '35.6', '47.1', '47.1', '48.8', '37.5'],
    ['1.05', '−7.77', '−8.16', '−8.95', '−9.12', '37.8', '45.2', '46.3', '48.2', '38.7'],
    ['1.10', '−6.47', '−6.77', '−7.52', '−7.57', '41.7', '40.5', '41.2', '44.1', '36.9'],
]
t = table(s, 6.6, 1.65, 6.55, rows, [0.52] + [0.67] * 4 + [0.6] + [0.67] * 4, size=10.5, row_h=0.37)
for i in range(len(rows)):
    for j in range(10):
        t.cell(i, j).margin_left = t.cell(i, j).margin_right = Emu(40000)
t.cell(0, 1).merge(t.cell(0, 4))
t.cell(0, 5).merge(t.cell(0, 9))
BLUE, BLUEH = RGBColor(0xE3, 0xEE, 0xFA), RGBColor(0x2A, 0x78, 0xD6)
PINK, PINKH = RGBColor(0xF9, 0xE1, 0xE4), RGBColor(0xA4, 0x00, 0x1D)
GREYH = RGBColor(0x66, 0x66, 0x66)
kind = {1: 'b', 2: 'b', 3: 'r', 4: 'r', 5: 'g', 6: 'b', 7: 'b', 8: 'r', 9: 'r'}
for j, k in kind.items():
    for i in range(1, len(rows)):
        c = t.cell(i, j)
        c.fill.solid()
        if i == 1:
            c.fill.fore_color.rgb = {'b': BLUEH, 'r': PINKH, 'g': GREYH}[k]
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.bold = True
                    run.font.color.rgb = RGBColor(0xff, 0xff, 0xff)
        else:
            c.fill.fore_color.rgb = {'b': BLUE, 'r': PINK, 'g': GREY}[k]
            if j in (4, 9):
                for p in c.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.bold = True
c = t.cell(1, 0)
for p in c.text_frame.paragraphs:
    for run in p.runs:
        run.font.bold = True
        run.font.color.rgb = RGBColor(0xff, 0xff, 0xff)
c.fill.solid()
c.fill.fore_color.rgb = RED
textbox(s, 6.6, 5.15, 6.55, 1.9, [
    ('blue: 1D models (pyDFCSR, Tao); red: 2D without (no F⊥) and with the transverse force; CSR off grey',
     dict(size=10.5, color=MUTED)),
    ('2D loses 15–35% more than 1D; the excess is in B2RE (1.5–3×)', B),
    ('projected εnx: 2D at or below CSR off up to f = 1.00, 1D and no-T 25–30% above from f = 0.98', B),
    ('transverse force: energy ≤ 5%, emittance growth ×½', B)], size=11.5)

# 7 ------------------------------------------------------------------------------------------------ BC20 props
s = content_slide('BC20 scan: projected and slice properties')
picture(s, os.path.join(BC, 'scan_chirp_props.png'), 0.3, 1.3, w=8.9)
textbox(s, 9.35, 1.4, 3.7, 5.6, [
    ('Peak current: max compression at f ≈ 0.98 (73 kA off); CSR lowers it to 62–67 kA', B),
    ('Projected εnx with nothing removed: 2D below CSR off for f ≤ 1, 1D and no-T above', B),
    ('3rd order: CSR growth peaks at f ≈ 1.02–1.05; 2D ≈ ½ of 1D / no-T', B),
    ('rms energy spread: CSR lowers it by 1–4 MeV in every model — not a discriminator', B),
    ('Slice energy spread: dominated by the folded phase space (2 → 45 MeV), CSR ≤ 10–20%', B),
    ('Peak slice: 2D slice εnx ≈ CSR off near max compression; 1D up to 2×', B)], size=12.5)

# 8 ------------------------------------------------------------------------------------------------ predicted measurements
s = content_slide('BC20: predicted measurements downstream',
                  'ENDBC20 beams tracked to the dump with Tao (no collective effects after BC20)')
picture(s, os.path.join(BC, 'scan_transport.png'), 0.3, 1.6, w=8.4)
textbox(s, 8.85, 1.65, 4.2, 5.3, [
    ('IP emittance (IPWS1, projected): f = 1: 2D 33, 1D 50, off 22 µm; f = 0.98: 26 / 43 / 21 µm → a quad scan vs '
     'chirp separates the models', B),
    ('BPMs M4FF, M5FF, M1EX, M3EX: R16 from ENDBC20 ≈ 0 → they see the CSR centroid (Δx₀, Δx′₀), not the energy; '
     'Δx/η·E gives −4…−22 MeV vs true −2.4…−9.2', B),
    ('4-BPM fit recovers (Δx₀, Δx′₀) to ~5%: f = 1: Δx′₀ = −12 (2D), −14 (1D), −20 µrad (no-T)', B),
    ('Dump-screen spectrum (PDUMP): all models within 1–4%', B),
    ('Caveat: machine knob is the L2 phase (also nonlinear chirp, wakes); compare changes vs chirp', dict(bullet=True, color=MUTED))],
    size=12.5)

# 9 ------------------------------------------------------------------------------------------------ chicane setup
s = content_slide('4-dipole chicane: setup and convergence',
                  '5 GeV, 1 nC, σz 200 µm, 1M particles; chirp shear −180·f GeV/c/m; max compression at f ≈ 1.12 (160 kA)')
table(s, 0.5, 1.75, 6.4, [
    ['spot check at f = 1.10', '⟨ΔE⟩ [MeV]', 'εnx 3rd [µm]'],
    ['recipe (±5σ x window)', '−35.00', '15.50'],
    ['2400 z bins', '−35.02', '15.50'],
    ['200 x′ nodes', '−35.05', '15.54'],
    ['2.5 cm exit kicks', '−35.01', '15.50'],
    ['±7σ x window', '−33.66', '15.05'],
    ['±9σ', '−33.56', '15.01'],
    ['±11σ (final)', '−33.59', '15.02'],
], [2.8, 1.8, 1.8], size=12, row_h=0.42)
callout(s, 7.2, 1.75, 5.6, 4.6, [
    ('Recipe: the BC20-converged settings where they carry over (quantile frame, 1200 z bins, cap 0.05, mesh '
     '40×160, 5 cm exit kicks), 20 m prehistory', B),
    ('As on BC20 the x window is the knob: ±5σ is 4% off at f = 1.10 (2.3% at f = 1.00, all in D3); ±7/9/11σ agree '
     'to 0.3% → final scan at ±11σ, 220 x′', B),
    ('z, x′, kicks: ≤ 0.3%', B),
    ('1D: same z smoothing as 2D; CSR off on the same particles', B),
    ('~40 min per 2D run on an A100; 16 runs in parallel on 4 nodes', B)], size=13)

# 9b ----------------------------------------------------------------------------------------------- chicane nominal table
s = content_slide('Chicane nominal case: F⊥ cancellation',
                  'f = 1.00 (σz 200 → 20 µm, 9.6 kA); at the chicane exit; every run vs CSR off on the same particles')
rows = [
    ['', 'CSR off', '1D (pyDFCSR)', '2D, no transverse force', '2D'],
    ['⟨ΔE⟩ [MeV]', '0', '−1.72', '−2.67', '−2.69'],
    ['εnx projected [µm]', '1.00', '1.56', '1.96', '1.51'],
    ['εnx, 1st-order η removed [µm]', '1.00', '1.53', '1.88', '1.45'],
    ['εnx, 3rd-order η removed [µm]', '1.00', '1.13', '1.22', '1.11'],
    ['peak-slice εnx [µm]', '1.00', '0.99', '0.99', '0.99'],
    ['peak current [kA]', '9.58', '9.29', '9.11', '9.25'],
    ['centroid Δx at the exit [µm]', '0', '+8.8', '+21.0', '+2.0'],
    ['centroid Δx′ at the exit [µrad]', '0', '−10.3', '−17.2', '−10.0'],
]
t = table(s, 0.9, 1.7, 11.5, rows, [3.9, 1.6, 1.9, 2.4, 1.7], size=13, row_h=0.47)
BLUE, BLUEH = RGBColor(0xE3, 0xEE, 0xFA), RGBColor(0x2A, 0x78, 0xD6)
PINK, PINKH = RGBColor(0xF9, 0xE1, 0xE4), RGBColor(0xA4, 0x00, 0x1D)
for j, (col, head) in ((2, (BLUE, BLUEH)), (3, (PINK, PINKH)), (4, (PINK, PINKH))):
    for i in range(len(rows)):
        c = t.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = head if i == 0 else col
        if j == 4 and i > 0:
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.bold = True
t.cell(0, 1).fill.solid()
t.cell(0, 1).fill.fore_color.rgb = RGBColor(0x66, 0x66, 0x66)
callout(s, 0.9, 6.05, 11.5, 0.95, [
    ('As on BC20: without F⊥ the 2D emittance growth and centroid offset exceed 1D (projected +96% vs +56%, Δx 21 vs '
     '9 µm); with F⊥ they drop to 1D\'s level or below (+51%, Δx 2 µm), while the energy is unchanged (−2.69 vs −2.67 '
     'MeV, 1.6× the 1D loss). The bunch is not yet short at f = 1: the peak slice is untouched; near maximum '
     'compression (f = 1.12) the same ordering holds, 2D 19.7 < 1D 24.4 < no-F⊥ 32.4 µm (3rd order).', dict(size=12.5))],
    size=12.5)

# 9c ----------------------------------------------------------------------------------------------- chicane per element
s = content_slide('Chicane nominal case: energy change per element',
                  'CSR mean energy change [keV] collected in each element (f = 1.00; 2D at the ±11σ x window)')
rows = [
    ['element', 'L [m]', '1D (pyDFCSR)', '2D, no F⊥', '2D', '2D / 1D'],
    ['D0', '0.10', '0.0', '0.0', '0.0', '—'],
    ['B1 (bend)', '0.50', '−2.6', '−3.2', '−3.2', '1.2'],
    ['D1', '5.01', '−66.1', '−56.5', '−56.5', '0.85'],
    ['B2 (bend)', '0.50', '−9.6', '−113.0', '−112.9', '11.8'],
    ['D2', '1.00', '−67.9', '−58.7', '−58.6', '0.86'],
    ['B3 (bend)', '0.50', '−128.6', '−607.8', '−606.3', '4.7'],
    ['D3', '5.01', '−930.7', '−1417.6', '−1422.7', '1.53'],
    ['B4 (bend)', '0.50', '−342.0', '−249.1', '−258.5', '0.76'],
    ['Df', '0.20', '−174.7', '−166.5', '−168.7', '0.97'],
    ['total', '13.31', '−1722', '−2672', '−2687', '1.56'],
]
model_table(s, 0.6, 1.75, 8.2, rows, [2.0, 1.0, 1.55, 1.35, 1.2, 1.1], ['', '', 'b', 'r', 'r', ''], size=12.5,
            row_h=0.42, bold_col=4, total_row=True)
textbox(s, 9.05, 1.8, 4.05, 5.2, [
    ('B1, D1, D2: 1D ≈ 2D (beam not yet tilted)', B),
    ('B2 and B3: 2D 12× and 5× the 1D loss — the dispersed, tilted beam (dx/dz large) radiates as a 2D ribbon, '
     '1D sees only λ(z)', B),
    ('D3 (drift after B3): 2D 1.5×, the 2D exit transient of B3', B),
    ('B4: 2D 24% below 1D (the bunch is short, 20 µm: Derbenev suppression)', B),
    ('F⊥: ≤ 4% in any element (B4); the energy is set by the longitudinal wake', B)], size=12.5)

# 9d ----------------------------------------------------------------------------------------------- chicane wakes
s = content_slide('Chicane nominal case: projected wakes, 2D vs 1D', 'f = 1.00; 2D at the ±11σ recipe, 1D with the same z smoothing')
picture(s, os.path.join(CH, 'chicane_wake_zproj_2d_vs_1d.png'), 0.3, 1.65, w=12.7)
textbox(s, 0.5, 5.7, 12.3, 1.3, [
    ('B1, D1, D2: 2D ≈ 1D. B2, B3: the 2D wake is a dip at the bunch centre, 5–10× the 1D one — the beam there is a '
     'dispersed, tilted ribbon (B3 exit map: ξ–z correlated), and 1D only sees its projected λ(z)', B),
    ('D3: the 2D exit transient of B3 is 1.5–4× 1D along the drift; B4, Df (bunch 20 µm, untilted): 2D ≈ 1D', B)],
    size=12.5)

# 10 ----------------------------------------------------------------------------------------------- chicane scan
s = content_slide('4-dipole chicane: chirp scan')
picture(s, os.path.join(CH, 'chicane_scan_props.png'), 0.3, 1.3, w=8.6)
table(s, 9.05, 1.4, 4.05, [
    ['f', '⟨ΔE⟩ 2D / noT / 1D', 'εnx 3rd'],
    ['0.80', '−0.86 / −0.86 / −0.56', '1.02/1.04/1.01'],
    ['0.90', '−1.33 / −1.33 / −0.84', '1.04/1.07/1.03'],
    ['1.00', '−2.69 / −2.67 / −1.72', '1.11/1.22/1.13'],
    ['1.05', '−5.73 / −5.53 / −3.78', '1.36/1.60/1.54'],
    ['1.08', '−17.6 / −15.4 / −13.6', '7.1/7.3/7.9'],
    ['1.10', '−33.6 / −31.6 / −32.4', '15.0/18.1/17.9'],
    ['1.12', '−46.5 / −59.0 / −41.6', '19.7/32.4/24.4'],
    ['1.15', '−17.1 / −14.5 / −10.8', '4.7/5.1/4.0'],
], [0.5, 2.0, 1.55], size=10, row_h=0.34)
textbox(s, 9.05, 4.75, 4.05, 2.3, [
    ('MeV; µm (CSR off 1.0)', dict(size=11, color=MUTED)),
    ('2D 1.5–1.6× the 1D loss on the long bunch; 1.0–1.6× near max compression', B),
    ('Emittance: 2D < 1D < no-T from f = 1.05 (achromat: the transverse force reduces the growth)', B),
    ('f ≥ 1.08: spike ~2 µm FWHM, current/slice numbers at the 0.5 µm bin limit', dict(bullet=True, color=MUTED))], size=11.5)

# 11 ----------------------------------------------------------------------------------------------- chicane per element
s = content_slide('4-dipole chicane: where the 2D excess comes from', 'CSR mean energy change collected in each element')
picture(s, os.path.join(CH, 'chicane_scan_elements.png'), 0.3, 1.65, w=8.8)
textbox(s, 9.3, 1.75, 3.8, 5.2, [
    ('f = 1.00 [keV], 2D / 1D:', dict(bold=True)),
    ('B1: −3.2 / −2.6, D1: −57 / −66 (beam not tilted: agree)', B),
    ('B2: −113 / −10', B),
    ('B3: −606 / −129', B),
    ('D3: −1423 / −931', B),
    ('B4: −259 / −342', B),
    ('The beam is dispersed and tilted in B2, B3 (dx/dz large): 1D sees only the projected λ(z); the tilted ribbon radiates '
     'differently — Derbenev\'s σx/(σz^{2/3}R^{1/3}) is large', B)], size=13)

# 12 ----------------------------------------------------------------------------------------------- Talman background
s = content_slide('The Talman cancellation', 'Does the transverse self-force in a bend matter? (talman_cancellation.md)')
callout(s, 0.6, 1.7, 6.0, 5.0, [
    ('Talman (1986): a centrifugal, γ-independent force ∝ (λ/R)·ln(r_o/σ⊥) in a bend', B),
    ('Lee (1990), Derbenev–Shiltsev (1996), Li–Derbenev (2002–05): it is cancelled by the kinetic-energy change of '
     'particles moving in the beam\'s own potential — on a closed orbit / through an achromat; a centripetal −2eκλ '
     'remains', B),
    ('Geloni et al. (2003): no effective cancellation in transients (entrance, exit)', B),
    ('Stupakov (2022): kinetic energy + the full transverse Lorentz force, Eq. 27; steady state Eq. 42 contains the '
     'Talman log explicitly', B),
    ('No published controlled benchmark "with vs without the transverse force"', dict(bullet=True, bold=True))], size=13.5)
callout(s, 6.9, 1.7, 5.9, 5.0, [
    ('pyDFCSR = scheme (i), consistently', dict(bold=True)),
    ('W = v·E (kinetic energy, Stupakov–Tang 2021), no potential-energy term', B),
    ('F⊥ = Stupakov 2022 Eq. 27 in 2D (Talman Coulomb term + ∂_tρ terms)', B),
    ('"2D, no transverse force" keeps the x-dependent kinetic-energy kick but drops its partner', B),
    ('BC20 and the chicane (achromats): the pair halves the emittance growth and the centroid kick; 2D without F⊥ ≈ 1D', B),
    ('Next: a single dipole — not an achromat', dict(bullet=True, bold=True))], size=13.5)

# 12b ---------------------------------------------------------------------------------------------- formulas
FM = os.path.join(RES, 'slides_bc20')         # talman_formulas.py
s = content_slide("Talman's force and Stupakov's formula", 'Gaussian units as in the sources; κ = 1/R, u = s − ct, λ normalised')
textbox(s, 0.5, 1.6, 12.3, 0.4, [('Talman (1986): unshielded line charge on a circle, offset x (Lee 1990, Eq. 42) — '
                                   'centrifugal, γ-independent, log-singular', dict(size=13, color=MUTED))])
picture(s, os.path.join(FM, 'talman_line.png'), 0.8, 1.95, h=0.45)
textbox(s, 0.5, 2.5, 12.3, 0.4, [('For a bunch (Derbenev & Shiltsev 1996, Eq. 48): the logarithm of the overtaking distance '
                                   'r_o ~ (σs²R)^{1/3} over the beam size', dict(size=13, color=MUTED))])
picture(s, os.path.join(FM, 'talman_bunch.png'), 0.8, 2.85, h=0.62)
textbox(s, 0.5, 3.6, 12.3, 0.4, [('Stupakov 2022 (PRAB 25, 014401), Eq. 42: the steady-state transverse Lorentz force on a '
                                   'Gaussian bunch (from Eq. 27, which pyDFCSR computes)', dict(size=13, color=MUTED))])
picture(s, os.path.join(FM, 'stupakov42.png'), 0.55, 4.0, w=11.9)
picture(s, os.path.join(FM, 'stupakovG.png'), 0.8, 4.75, h=0.55)
callout(s, 0.5, 5.55, 12.3, 1.45, [
    ('The first term of Eq. 42 is Talman\'s logarithm, ln(r_o/σ⊥) with r_o ~ (σz²R)^{1/3}; the rest are O(1) constants, the '
     'transverse profile G and the history integral (∝ λ′). G(x,y) (Eq. 41) is the profile average of −ln(|r−r′|²/σ⊥²); '
     'pyDFCSR\'s beam is flat (2D), hence Eq. 44.', B),
    ('In the code\'s units: F⊥ [MeV/m] = 8.98755×10³ · Q[C] · (the bracket), the same CSR scaling as the longitudinal wake.', B)],
    size=12.5)

# 12c ---------------------------------------------------------------------------------------------- Eq. 42 and the cancellation
s = content_slide('Eq. 42 and the cancellation', 'Stupakov 2022 Sec. II: s as time, canonical energy H = γmc² + eφ')
picture(s, os.path.join(FM, 'eom.png'), 0.8, 1.65, h=0.6)
picture(s, os.path.join(FM, 'lee.png'), 9.6, 1.7, h=0.48)
textbox(s, 9.45, 2.2, 3.6, 0.4, [('Lee 1990: the kinetic energy changes along the beam\'s potential', dict(size=11, color=MUTED))])
picture(s, os.path.join(FM, 'renorm.png'), 0.8, 2.75, h=0.4)
table(s, 0.5, 3.4, 7.2, [
    ['term', 'Talman log?', 'in pyDFCSR'],
    ['e(E_x − B_y): the Lorentz force, Eq. 42', 'yes, centrifugal', 'F⊥ (2D transverse); matches Eq. 42 to < 1%'],
    ['−κeφ: potential part of the dispersion term', 'yes, opposite sign', 'inside W = v·E (kinetic ΔE), via its x dependence'],
    ['sum: the renormalized force', 'no → −2eκλ', 'not added; must emerge from the tracking'],
], [2.85, 1.45, 2.9], size=11, row_h=0.62)
callout(s, 7.95, 3.4, 4.9, 3.6, [
    ('What each test checks', dict(bold=True)),
    ('Eq. 42 vs code (slide 21): the bare force, i.e. Talman\'s force itself — not the cancellation', B),
    ('Achromat (BC20, chicane; slides 6, 12): the x-dependent ΔE, turned into x, x′ by the dispersion, and F⊥ cancel — 2D '
     'growth ≈ ½ of "no F⊥"', B),
    ('Single bend + drift (slide 20): no closure — F⊥\'s kick stays in x′, the potential part stays in δ (Li\'s "pseudo '
     'energy spread") → the uncancelled Talman force', B),
    ('Not yet done: the particle-level test, Δδ(x) at the exit vs −eφ(x), and x′ in canonical variables → −2eκλ',
     dict(bullet=True, color=MUTED))], size=12)
textbox(s, 0.5, 6.0, 7.2, 1.1, [
    ('A code is consistent if it uses kinetic ΔE with the full transverse Lorentz force (pyDFCSR, TraFiC4, CSRtrack 3D) '
     'or canonical ΔH with the renormalized force; mixing them (kinetic ΔE without F⊥, as "2D, no F⊥", or a 1D wake plus −2eκλ) double-counts '
     'or omits eφ/R.', dict(size=12, color=MUTED))])

# 13 ----------------------------------------------------------------------------------------------- single dipole
s = content_slide('Single dipole: where the transverse force shows',
                  'R = 10 m, σz 20 µm, 5 GeV, 1 nC, no chirp; 1 m drift after; top: length scan; bottom: beam-size scan')
picture(s, os.path.join(DP, 'dipole_study.png'), 0.3, 1.65, w=12.7)
textbox(s, 0.5, 6.85, 12.3, 0.5, [
    'Energy follows Derbenev (2D/1D 0.98 → 0.18 for σx/(σz^{2/3}R^{1/3}) 0.03 → 1.26), untouched by F⊥.  '
    'F⊥ adds growth (+0.9…+4.4 µm over 0.5…10 L_f) and an outward kick (+12 µrad at σx 50 µm → +2.6 at 2 mm): '
    'dominant in short bends, relatively smaller in long ones.'], size=12, color=MUTED)

# 14 ----------------------------------------------------------------------------------------------- analytic check
s = content_slide('Single dipole vs Stupakov\'s steady-state formula',
                  'F⊥ from PRAB 25, 014401 Eq. 42 with the flat-beam G(x) (Eq. 44); σx 50 µm, σz 20 µm, R 10 m')
picture(s, os.path.join(DP, 'dipole_analytic_dp_2d_sx50.png'), 0.3, 1.65, w=8.3)
table(s, 8.8, 1.75, 4.3, [
    ['σx (L = 2 L_f)', 'code Δx′ (2D − noT)', 'analytic ⟨F⟩L/E'],
    ['50 µm', '+15.1 µrad', '+14.2'],
    ['200 µm', '+9.3', '+9.2'],
    ['500 µm', '+6.0', '+5.8'],
    ['1 mm', '+4.0', '+3.3'],
    ['2 mm', '+2.5', '+0.8'],
], [1.25, 1.65, 1.4], size=11.5, row_h=0.4)
textbox(s, 8.8, 4.35, 4.3, 2.7, [
    ('Force map: < 1% from 1.45 L_f into the bend (z profile at ξ = 0, ±σx; x profile = Talman log)', B),
    ('Centroid kick: 1–6% for σx ≤ 500 µm; at 1–2 mm R51 tilts and lengthens the beam in the bend (σz 75–147 µm) — '
     'outside Eq. 42', B),
    ('→ the single-dipole result is Talman\'s force, not a numerical artefact', dict(bullet=True, bold=True))], size=12.5)

# 15 ----------------------------------------------------------------------------------------------- conclusions
s = content_slide('Where 2D vs 1D matters')
callout(s, 0.6, 1.5, 6.0, 5.3, [
    ('Energy (longitudinal wake)', dict(bold=True)),
    ('large Derbenev parameter σx/(σz^{2/3}R^{1/3}): wide or tilted beam in the bend — the last bends of a compressor '
     '(BC20 B2RE ×1.5–3, chicane B2/B3)', B),
    ('short bends: the exit transient (single dipole 0.5 L_f: 2D/1D = 0.19)', B),
    ('drifts after bends with a pedestal: its radiation reaches the spike (BC20)', B),
    ('the transverse force barely changes the energy, except at maximum compression', B)], size=14)
callout(s, 6.9, 1.5, 5.9, 5.3, [
    ('Transverse (emittance, centroid)', dict(bold=True)),
    ('achromats (BC20, chicane): F⊥ cancels part of the dispersive growth: 2D ≈ ½ of 1D / no-T', B),
    ('single bend + drift: F⊥ adds growth and an outward kick (uncancelled Talman force), largest for thin beams and '
     'short bends', B),
    ('1D codes give no F⊥ → overestimate the growth in achromats, miss it in non-achromatic transport', B),
    ('Open: L2-phase scan with matched beams (needs FACET2_S2E); measurement plan for IP emittance and the 4-BPM '
     'centroid vs chirp', dict(bullet=True, color=MUTED))], size=14)

prs.save(OUTFILE)
print('wrote', OUTFILE, len(prs.slides._sldIdLst), 'slides')
