"""
PDF rendering for homework sessions.

Kept separate from AI_API.py — this is document layout, not model work.
"""
import re
from datetime import datetime
from io import BytesIO

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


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
    """Best-effort LaTeX → plain-text fallback.

    NOTE: renders math as plain text. Adequate for prose/arithmetic; will
    visually degrade for fractions, exponents, subscripts. Upgrading this to
    matplotlib.mathtext or sympy.preview is a follow-up (see review item #11).
    """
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


def _rich(text, body_style):
    """Paragraph with consistent newline → <br/> handling (review item #19)."""
    return Paragraph(
        _esc(_clean_latex(text or "")).replace("\n", "<br/>"),
        body_style,
    )


def generate_homework_pdf_bytes(session_data):
    """Build a PDF from a homework session dict and return bytes.

    Reads:
        session_data['course'], ['created_at'],
        session_data['questions'][i]['text' | 'options' | 'ai_answer' | 'user_answer' | 'evaluation']
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=20, spaceAfter=14)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4)
    body_style = ParagraphStyle("B", parent=styles["BodyText"], fontSize=10.5, leading=14, alignment=TA_LEFT)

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
        story.append(_rich(q.get("text", ""), body_style))

        if q.get("options"):
            for opt in q["options"]:
                story.append(Paragraph(f"&nbsp;&nbsp;• {_esc(_clean_latex(opt))}", body_style))

        ans = q.get("ai_answer") or {}
        if ans.get("text"):
            story.append(Spacer(1, 6))
            story.append(Paragraph("Answer:", h2_style))
            story.append(_rich(ans["text"], body_style))
            if ans.get("sources"):
                story.append(Spacer(1, 4))
                story.append(Paragraph("<i>Sources:</i>", body_style))
                for s in ans["sources"]:
                    snippet = _esc(_clean_latex((s.get("snippet") or "")[:200]))
                    story.append(
                        Paragraph(
                            f"&nbsp;&nbsp;• {_esc(s.get('topic', ''))}: {snippet}…",
                            body_style,
                        )
                    )

        if q.get("user_answer"):
            story.append(Spacer(1, 6))
            story.append(Paragraph("Your Attempt:", h2_style))
            story.append(_rich(q["user_answer"], body_style))

        ev = q.get("evaluation")
        if ev:
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                f"Evaluation: {ev.get('score', 0)}/10 — {_esc(ev.get('verdict', ''))}",
                h2_style,
            ))
            story.append(_rich(ev.get("feedback", ""), body_style))
            if ev.get("missing_points"):
                story.append(Paragraph("<i>Missing points:</i>", body_style))
                for mp in ev["missing_points"]:
                    story.append(
                        Paragraph(f"&nbsp;&nbsp;• {_esc(_clean_latex(mp))}", body_style)
                    )

        if i < len(questions):
            story.append(PageBreak())

    doc.build(story)
    return buffer.getvalue()