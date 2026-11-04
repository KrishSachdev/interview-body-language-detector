"""
Generates a polished 5-slide PowerPoint presentation for the
Professional Interview Copilot (CVA) project.

Slides focus on WHAT the project is and WHY it matters.
The HOW is reserved for the live demo.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ── Colour Palette ──────────────────────────────────────────────
DARK_BG       = RGBColor(0x0F, 0x17, 0x2A)   # Deep navy
ACCENT_BLUE   = RGBColor(0x38, 0xBD, 0xF8)   # Cyan accent
ACCENT_GREEN  = RGBColor(0x10, 0xB9, 0x81)   # Emerald
ACCENT_RED    = RGBColor(0xEF, 0x44, 0x44)   # Red for problem
ACCENT_PURPLE = RGBColor(0xA7, 0x8B, 0xFA)   # Soft purple
WHITE         = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY    = RGBColor(0x94, 0xA3, 0xB8)   # Muted text
MID_GRAY      = RGBColor(0xCB, 0xD5, 0xE1)
CARD_BG       = RGBColor(0x1E, 0x29, 0x3B)   # Slightly lighter navy


def set_slide_bg(slide, color):
    """Fill entire slide background with a solid colour."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, left, top, width, height, text, 
                 font_size=18, bold=False, color=WHITE, alignment=PP_ALIGN.LEFT,
                 font_name="Calibri", line_spacing=1.3):
    """Helper to add a styled text box."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = alignment
    p.space_after = Pt(0)
    p.line_spacing = Pt(font_size * line_spacing)
    return txBox, tf


def add_bullet_list(slide, left, top, width, height, items, 
                    font_size=16, color=WHITE, font_name="Calibri",
                    bullet_color=ACCENT_BLUE):
    """Add a bulleted list to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = font_name
        p.space_after = Pt(8)
        p.line_spacing = Pt(font_size * 1.5)
        p.level = 0
        # Bullet character
        p.bullet = True
    return txBox


def add_rounded_rect(slide, left, top, width, height, fill_color, text="",
                     font_size=14, font_color=WHITE, bold=False):
    """Add a rounded rectangle card with centred text."""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.fill.background()  # No outline
    shape.shadow.inherit = False

    # Adjust corner rounding
    shape.adjustments[0] = 0.1

    if text:
        tf = shape.text_frame
        tf.word_wrap = True
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(font_size)
        p.font.color.rgb = font_color
        p.font.bold = bold
        p.font.name = "Calibri"
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return shape


def add_accent_line(slide, left, top, width, color=ACCENT_BLUE):
    """Thin horizontal accent line."""
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, left, top, width, Pt(3)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()
    return line

def add_multiline_textbox(slide, left, top, width, height, lines,
                          font_name="Calibri"):
    """Add a textbox with multiple styled paragraphs.
    `lines` is a list of dicts: {'text', 'size', 'bold', 'color', 'align', 'space_after'}
    """
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line.get("text", "")
        p.font.size = Pt(line.get("size", 16))
        p.font.bold = line.get("bold", False)
        p.font.color.rgb = line.get("color", WHITE)
        p.font.name = font_name
        p.alignment = line.get("align", PP_ALIGN.LEFT)
        p.space_after = Pt(line.get("space_after", 6))
        p.line_spacing = Pt(line.get("size", 16) * 1.4)
    return txBox


# ════════════════════════════════════════════════════════════════
#  SLIDE BUILDERS
# ════════════════════════════════════════════════════════════════

def build_slide_1_title(prs):
    """SLIDE 1 – Title Slide"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
    set_slide_bg(slide, DARK_BG)

    # Accent line
    add_accent_line(slide, Inches(1.5), Inches(2.2), Inches(1.5), ACCENT_BLUE)

    # Title
    add_text_box(slide, Inches(1.5), Inches(2.2), Inches(7), Inches(1),
                 "Interview Body Language Detection",
                 font_size=32, bold=True, color=WHITE)

    # Subtitle
    add_text_box(slide, Inches(1.5), Inches(3.1), Inches(7), Inches(0.6),
                 "Real-Time Body Language Analysis for Interview Preparation",
                 font_size=18, bold=False, color=LIGHT_GRAY)

    # Course / Team info
    add_multiline_textbox(slide, Inches(1.5), Inches(3.8), Inches(6.5), Inches(1.6), [
        {"text": "Computer Vision & Applications  •  Semester 10 Final Project", "size": 13, "bold": True, "color": ACCENT_BLUE, "space_after": 6},
        {"text": "E002 – Hrushikesh Badgujar", "size": 13, "bold": False, "color": LIGHT_GRAY, "space_after": 2},
        {"text": "E029 – Krish Mahajan", "size": 13, "bold": False, "color": LIGHT_GRAY, "space_after": 2},
        {"text": "E030 – Arnav Mahajan", "size": 13, "bold": False, "color": LIGHT_GRAY, "space_after": 0},
    ])

    # Tech badge pills at bottom
    techs = ["MediaPipe", "OpenCV", "Streamlit", "Python"]
    x_start = Inches(1.5)
    for tech in techs:
        add_rounded_rect(slide, x_start, Inches(5.6), Inches(1.4), Inches(0.4),
                         CARD_BG, tech, font_size=11, font_color=ACCENT_BLUE, bold=True)
        x_start += Inches(1.6)


def build_slide_2_problem(prs):
    """SLIDE 2 – The Problem (WHY)"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Section label
    add_text_box(slide, Inches(0.8), Inches(0.4), Inches(3), Inches(0.4),
                 "THE PROBLEM", font_size=12, bold=True, color=ACCENT_RED)
    add_accent_line(slide, Inches(0.8), Inches(0.75), Inches(1), ACCENT_RED)

    # Heading
    add_text_box(slide, Inches(0.8), Inches(0.9), Inches(8), Inches(0.8),
                 "Why Body Language Matters in Interviews",
                 font_size=28, bold=True, color=WHITE)

    # Stat cards – left column
    stats = [
        ("55%", "of communication is\nnon-verbal (Mehrabian)"),
        ("33%", "of hiring decisions are\nmade in the first 90 seconds"),
        ("70%", "of candidates feel\nunprepared for body language"),
    ]
    y = Inches(2.0)
    for number, desc in stats:
        # Number
        add_text_box(slide, Inches(0.8), y, Inches(1.2), Inches(0.6),
                     number, font_size=32, bold=True, color=ACCENT_BLUE,
                     alignment=PP_ALIGN.LEFT)
        # Description
        add_text_box(slide, Inches(2.1), y + Inches(0.05), Inches(3), Inches(0.6),
                     desc, font_size=13, bold=False, color=LIGHT_GRAY,
                     alignment=PP_ALIGN.LEFT)
        y += Inches(1.0)

    # Right column – pain points
    add_text_box(slide, Inches(5.6), Inches(2.0), Inches(4), Inches(0.4),
                 "Key Pain Points", font_size=16, bold=True, color=ACCENT_PURPLE)

    pain_points = [
        "No objective way to evaluate non-verbal cues during practice",
        "Traditional mock interviews are expensive & hard to schedule",
        "Lack of real-time, actionable feedback on posture & gestures",
        "Candidates are unaware of nervous habits (fidgeting, eye aversion)",
    ]
    add_bullet_list(slide, Inches(5.6), Inches(2.5), Inches(4), Inches(3.5),
                    pain_points, font_size=13, color=MID_GRAY, bullet_color=ACCENT_RED)


def build_slide_3_objective(prs):
    """SLIDE 3 – The Objective (WHAT)"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Section label
    add_text_box(slide, Inches(0.8), Inches(0.4), Inches(3), Inches(0.4),
                 "THE OBJECTIVE", font_size=12, bold=True, color=ACCENT_GREEN)
    add_accent_line(slide, Inches(0.8), Inches(0.75), Inches(1), ACCENT_GREEN)

    # Heading
    add_text_box(slide, Inches(0.8), Inches(0.9), Inches(8), Inches(0.8),
                 "What We Built",
                 font_size=28, bold=True, color=WHITE)

    # Mission statement
    add_text_box(slide, Inches(0.8), Inches(1.7), Inches(8.5), Inches(0.8),
                 "A real-time, webcam-based interview preparation tool that uses computer vision "
                 "to analyse body language and provide instant, actionable feedback — making "
                 "professional interview coaching accessible to everyone.",
                 font_size=15, bold=False, color=LIGHT_GRAY)

    # Four feature cards in a 2×2 grid
    features = [
        ("👁️  Eye Contact", "Detects if eyes are open and\nengaged using Face Mesh\niris landmarks", ACCENT_BLUE),
        ("🧍  Posture Detection", "Monitors shoulder symmetry\nand head position to flag\nslouching using Pose landmarks", ACCENT_GREEN),
        ("📺  Live Feedback Overlay", "Provides simple on-screen\ntext feedback during the\nsimulated interview session", ACCENT_PURPLE),
        ("📝  Post-Session Summary", "Generates a text summary\ndetailing identified issues and\nimprovement suggestions", RGBColor(0xFB, 0xBF, 0x24)),
    ]

    positions = [
        (Inches(0.8), Inches(3.0)),
        (Inches(5.2), Inches(3.0)),
        (Inches(0.8), Inches(4.7)),
        (Inches(5.2), Inches(4.7)),
    ]

    for (title, desc, accent), (x, y) in zip(features, positions):
        # Card background
        add_rounded_rect(slide, x, y, Inches(4.1), Inches(1.4), CARD_BG)
        # Title
        add_text_box(slide, x + Inches(0.25), y + Inches(0.15), Inches(3.6), Inches(0.4),
                     title, font_size=15, bold=True, color=accent)
        # Description
        add_text_box(slide, x + Inches(0.25), y + Inches(0.55), Inches(3.6), Inches(0.8),
                     desc, font_size=12, bold=False, color=LIGHT_GRAY)


def build_slide_4_architecture(prs):
    """SLIDE 4 – System Pipeline Overview"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Section label
    add_text_box(slide, Inches(0.8), Inches(0.4), Inches(3), Inches(0.4),
                 "SYSTEM OVERVIEW", font_size=12, bold=True, color=ACCENT_BLUE)
    add_accent_line(slide, Inches(0.8), Inches(0.75), Inches(1), ACCENT_BLUE)

    # Heading
    add_text_box(slide, Inches(0.8), Inches(0.9), Inches(8), Inches(0.6),
                 "End-to-End Pipeline",
                 font_size=28, bold=True, color=WHITE)

    # Pipeline stages as connected cards
    stages = [
        ("1", "CAPTURE", "Webcam → OpenCV\n720p @ 30 fps", ACCENT_BLUE),
        ("2", "DETECT", "MediaPipe\nFace · Pose", ACCENT_GREEN),
        ("3", "ANALYSE", "Scoring Engine\nEye · Posture", ACCENT_PURPLE),
        ("4", "FEEDBACK", "Real-Time Cards\nStreamlit Dashboard", RGBColor(0xFB, 0xBF, 0x24)),
        ("5", "REPORT", "HTML Summary\nDownloadable Report", ACCENT_RED),
    ]

    card_w = Inches(1.65)
    card_h = Inches(1.8)
    gap = Inches(0.18)
    start_x = Inches(0.55)
    y = Inches(1.9)

    for i, (num, title, desc, accent) in enumerate(stages):
        x = start_x + i * (card_w + gap)
        # Card
        add_rounded_rect(slide, x, y, card_w, card_h, CARD_BG)
        # Step number circle
        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.55), y + Inches(0.15), Inches(0.45), Inches(0.45))
        circle.fill.solid()
        circle.fill.fore_color.rgb = accent
        circle.line.fill.background()
        tf = circle.text_frame
        tf.paragraphs[0].text = num
        tf.paragraphs[0].font.size = Pt(16)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = DARK_BG
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE

        # Title
        add_text_box(slide, x + Inches(0.1), y + Inches(0.7), card_w - Inches(0.2), Inches(0.35),
                     title, font_size=13, bold=True, color=accent, alignment=PP_ALIGN.CENTER)
        # Description
        add_text_box(slide, x + Inches(0.1), y + Inches(1.05), card_w - Inches(0.2), Inches(0.7),
                     desc, font_size=10, bold=False, color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

        # Arrow between cards
        if i < len(stages) - 1:
            arrow_x = x + card_w + Inches(0.02)
            add_text_box(slide, arrow_x, y + Inches(0.65), Inches(0.18), Inches(0.35),
                         "→", font_size=18, bold=True, color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)

    # Module mapping
    add_text_box(slide, Inches(0.8), Inches(4.2), Inches(8.5), Inches(0.4),
                 "Project Modules", font_size=16, bold=True, color=WHITE)

    modules = [
        ("core/capture.py", "Camera I/O", ACCENT_BLUE),
        ("core/detection.py", "Landmark Detection", ACCENT_GREEN),
        ("core/scoring.py", "Behaviour Scoring", ACCENT_PURPLE),
        ("ui/app.py", "Streamlit Interface", RGBColor(0xFB, 0xBF, 0x24)),
        ("reporting/generator.py", "Report Generation", ACCENT_RED),
    ]

    x_mod = Inches(0.8)
    for filename, role, color in modules:
        add_rounded_rect(slide, x_mod, Inches(4.7), Inches(1.65), Inches(0.7),
                         CARD_BG)
        add_text_box(slide, x_mod + Inches(0.08), Inches(4.75), Inches(1.5), Inches(0.3),
                     filename, font_size=9, bold=True, color=color, alignment=PP_ALIGN.CENTER)
        add_text_box(slide, x_mod + Inches(0.08), Inches(5.0), Inches(1.5), Inches(0.3),
                     role, font_size=9, bold=False, color=LIGHT_GRAY, alignment=PP_ALIGN.CENTER)
        x_mod += Inches(1.82)


def build_slide_5_impact(prs):
    """SLIDE 5 – Impact & Next Steps"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Section label
    add_text_box(slide, Inches(0.8), Inches(0.4), Inches(3), Inches(0.4),
                 "IMPACT & FUTURE SCOPE", font_size=12, bold=True, color=ACCENT_GREEN)
    add_accent_line(slide, Inches(0.8), Inches(0.75), Inches(1), ACCENT_GREEN)

    # Heading
    add_text_box(slide, Inches(0.8), Inches(0.9), Inches(8), Inches(0.6),
                 "Why This Matters & What's Next",
                 font_size=28, bold=True, color=WHITE)

    # Impact items – left side
    add_text_box(slide, Inches(0.8), Inches(1.8), Inches(4), Inches(0.4),
                 "Impact", font_size=18, bold=True, color=ACCENT_BLUE)

    impacts = [
        "Democratises interview coaching — free, on-demand, private",
        "Zero data leaves the device — fully local, no cloud dependency",
        "Provides quantitative, reproducible metrics (not subjective opinions)",
        "Sub-second feedback loop enables real-time behavioural correction",
    ]
    add_bullet_list(slide, Inches(0.8), Inches(2.3), Inches(4.2), Inches(2.8),
                    impacts, font_size=13, color=MID_GRAY)

    # Future scope – right side
    add_text_box(slide, Inches(5.4), Inches(1.8), Inches(4), Inches(0.4),
                 "Future Scope", font_size=18, bold=True, color=ACCENT_PURPLE)

    future = [
        "Hand Fidget Detection — track wrist velocity to flag restlessness",
        "Smile Detection — lip-corner distance to assess candidate warmth",
        "Hand Gesture Analysis — classify common interview gestures",
        "Behavioral Dashboard — post-session timeline and trend analysis",
    ]
    add_bullet_list(slide, Inches(5.4), Inches(2.3), Inches(4.2), Inches(2.8),
                    future, font_size=13, color=MID_GRAY)

    # Bottom CTA
    add_rounded_rect(slide, Inches(2.5), Inches(5.4), Inches(5), Inches(0.7),
                     ACCENT_BLUE,
                     "Live Demo →  Let's see it in action!",
                     font_size=16, font_color=DARK_BG, bold=True)


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════

def main():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(6.5)  # 16:10-ish widescreen

    build_slide_1_title(prs)
    build_slide_2_problem(prs)
    build_slide_3_objective(prs)
    build_slide_4_architecture(prs)
    build_slide_5_impact(prs)

    output_path = "Interview_Body_Language_Detection_Presentation.pptx"
    prs.save(output_path)
    print(f"\n[+] Presentation saved to: {output_path}")
    print(f"   Slides: {len(prs.slides)}")

if __name__ == "__main__":
    main()
