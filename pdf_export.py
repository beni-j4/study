"""PDF rendering for homework sessions with proper LaTeX math rendering.

Math is rendered to PNG with matplotlib.mathtext (no LaTeX install required)
and embedded as inline images via ReportLab's <img> markup. Falls back to
plain-text LaTeX cleanup when a formula can't be parsed.
"""
import io
import os
import re
import tempfile
from datetime import datetime
from io import BytesIO

from PIL import Image
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend for servers
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties
    _MATH_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    print(f"[pdf_export] matplotlib mathtext unavailable — LaTeX will be "
          f"rendered as plain text. Reason: {_e}")
    _MATH_AVAILABLE = False

# Render at higher DPI so math stays crisp in print
_MATH_DPI = 200
# Points-per-pixel to convert rendered PNG back to typographic size
_PTS_PER_PX = 72.0 / _MATH_DPI
# If a formula renders wider than this, scale it down to fit
_MAX_MATH_WIDTH_PT = 400

# Match $$...$$ (display) first, then $...$ (inline)
_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)


def _esc(t):
    if not t:
        return ""
    return (
        str(t)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _clean_latex(t):
    """Fallback plain-text cleanup for expressions mathtext can't parse."""
    if not t:
        return ""
    t = str(t)
    t = re.sub(r"\$\$(.+?)\$\$", r"\1", t, flags=re.DOTALL)
    t = re.sub(r"\$(.+?)\$", r"\1", t)
    subs = [
        (r"\\frac\{(.+?)\}\{(.+?)\}", r"(\1)/(\2)"),
        (r"\\times", "×"), (r"\\cdot", "·"), (r"\\div", "÷"),
        (r"\\pm", "±"), (r"\\sqrt\{(.+?)\}", r"√(\1)"),
        (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\gamma", "γ"),
        (r"\\pi", "π"), (r"\\theta", "θ"), (r"\\lambda", "λ"),
        (r"\\Delta", "Δ"), (r"\\infty", "∞"),
        (r"\\rightarrow", "→"), (r"\\leftarrow", "←"),
        (r"\\leq", "≤"), (r"\\geq", "≥"), (r"\\neq", "≠"),
    ]
    for pat, repl in subs:
        t = re.sub(pat, repl, t)
    t = re.sub(r"\\[a-zA-Z]+\{?\}?", "", t)
    t = t.replace("{", "").replace("}", "")
    return t


def _render_math_png(latex, fontsize=10.5):
    """Render a LaTeX expression to PNG bytes. Returns None on failure."""
    if not _MATH_AVAILABLE:
        return None
    # Write to a temp file — mathtext.math_to_image needs a real path
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".png")
    os.close(tmp_fd)
    try:
        prop = FontProperties(size=fontsize)
        mathtext.math_to_image(
            f"${latex}$",
            tmp_path,
            prop=prop,
            dpi=_MATH_DPI,
            format="png",
        )
        with open(tmp_path, "rb") as f:
            return f.read()
    except Exception as e:
        # Most common cause: unsupported LaTeX command (e.g. \text{...})
        print(f"[pdf_export] math render failed for {latex!r}: {e}")
        return None
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _png_size_pt(png_bytes):
    """Return (width_pt, height_pt) for a rendered PNG, scaled to fit."""
    with Image.open(BytesIO(png_bytes)) as im:
        px_w, px_h = im.size
    w_pt = px_w * _PTS_PER_PX
    h_pt = px_h * _PTS_PER_PX
    if w_pt > _MAX_MATH_WIDTH_PT:
        scale = _MAX_MATH_WIDTH_PT / w_pt
        w_pt *= scale
        h_pt *= scale
    return w_pt, h_pt


class _MathRenderer:
    """Saves rendered formulas to a temp dir and caches by (latex, size)."""

    def __init__(self, tmpdir):
        self.tmpdir = tmpdir
        self.counter = 0
        self._cache = {}

    def get(self, latex, fontsize=10.5):
        """Returns (path, w_pt, h_pt) or None on failure."""
        key = (latex, fontsize)
        if key in self._cache:
            return self._cache[key]
        png = _render_math_png(latex, fontsize=fontsize)
        if not png:
            self._cache[key] = None
            return None
        w_pt, h_pt = _png_size_pt(png)
        path = os.path.join(self.tmpdir, f"math_{self.counter}.png")
        self.counter += 1
        with open(path, "wb") as f:
            f.write(png)
        result = (path, w_pt, h_pt)
        self._cache[key] = result
        return result


def _split_math(text):
    """Return list of (kind, content) where kind ∈ {'text', 'inline', 'display'}."""
    segments = []
    last_end = 0
    for m in _MATH_RE.finditer(text):
        if m.start() > last_end:
            segments.append(("text", text[last_end:m.start()]))
        if m.group(1) is not None:
            segments.append(("display", m.group(1)))
        else:
            segments.append(("inline", m.group(2)))
        last_end = m.end()
    if last_end < len(text):
        segments.append(("text", text[last_end:]))
    return segments


def _rich(text, body_style, renderer):
    """Build a Paragraph, substituting LaTeX with rendered PNGs where possible."""
    if not text:
        return Paragraph("", body_style)

    pieces = []
    for kind, content in _split_math(str(text)):
        if kind == "text":
            pieces.append(_esc(content).replace("\n", "<br/>"))
            continue

        # Math segment — try rendering at size matched to the style
        fontsize = 13.0 if kind == "display" else 10.5
        rendered = renderer.get(content, fontsize=fontsize)

        if rendered:
            path, w_pt, h_pt = rendered
            tag = f'<img src="{path}" width="{w_pt:.1f}" height="{h_pt:.1f}"/>'
            if kind == "display":
                pieces.append(f"<br/>{tag}<br/>")
            else:
                pieces.append(tag)
        else:
            # Fallback — strip LaTeX down to readable plain text
            cleaned = _esc(_clean_latex(f"${content}$"))
            pieces.append(f"<br/>{cleaned}<br/>" if kind == "display" else cleaned)

    return Paragraph("".join(pieces), body_style)


def generate_homework_pdf_bytes(session_data):
    """Build a PDF from a homework session dict and return bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        renderer = _MathRenderer(tmpdir)

        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "T", parent=styles["Title"], fontSize=20, spaceAfter=14
        )
        h2_style = ParagraphStyle(
            "H2", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4
        )
        body_style = ParagraphStyle(
            "B",
            parent=styles["BodyText"],
            fontSize=10.5,
            leading=16,  # extra leading so inline math doesn't overlap
            alignment=TA_LEFT,
        )

        created_raw = session_data.get("created_at", "")
        try:
            created_str = datetime.fromisoformat(created_raw).strftime("%Y-%m-%d %H:%M")
        except Exception:
            created_str = created_raw

        story = []
        course_label = session_data.get("course") or "General"
        story.append(Paragraph(f"Homework: {_esc(course_label)}", title_style))
        story.append(Paragraph(f"Generated: {_esc(created_str)}", body_style))
        story.append(Spacer(1, 14))

        questions = session_data.get("questions", [])
        for i, q in enumerate(questions, 1):
            story.append(Paragraph(f"Q{i}.", h2_style))
            story.append(_rich(q.get("text", ""), body_style, renderer))

            if q.get("options"):
                for opt in q["options"]:
                    story.append(Paragraph(
                        f"&nbsp;&nbsp;• ", body_style
                    ))  # placeholder — see below
                    # Render option text with math support in a separate para
                    story[-1] = _rich(f"&nbsp;&nbsp;• {opt}", body_style, renderer)

            ans = q.get("ai_answer") or {}
            if ans.get("text"):
                story.append(Spacer(1, 6))
                story.append(Paragraph("Answer:", h2_style))
                story.append(_rich(ans["text"], body_style, renderer))

                if ans.get("sources"):
                    story.append(Spacer(1, 4))
                    story.append(Paragraph("<i>Sources:</i>", body_style))
                    for s in ans["sources"]:
                        snippet = (s.get("snippet") or "")[:200]
                        story.append(_rich(
                            f"&nbsp;&nbsp;• {_esc(s.get('topic', ''))}: {snippet}…",
                            body_style,
                            renderer,
                        ))

            if q.get("user_answer"):
                story.append(Spacer(1, 6))
                story.append(Paragraph("Your Attempt:", h2_style))
                story.append(_rich(q["user_answer"], body_style, renderer))

            ev = q.get("evaluation")
            if ev:
                story.append(Spacer(1, 4))
                story.append(Paragraph(
                    f"Evaluation: {ev.get('score', 0)}/10 — "
                    f"{_esc(ev.get('verdict', ''))}",
                    h2_style,
                ))
                story.append(_rich(ev.get("feedback", ""), body_style, renderer))
                if ev.get("missing_points"):
                    story.append(Paragraph("<i>Missing points:</i>", body_style))
                    for mp in ev["missing_points"]:
                        story.append(_rich(
                            f"&nbsp;&nbsp;• {mp}", body_style, renderer
                        ))

            if i < len(questions):
                story.append(PageBreak())

        doc.build(story)
        return buffer.getvalue()
