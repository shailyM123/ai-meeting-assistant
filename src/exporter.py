"""Export meeting analysis and transcript to TXT and PDF formats."""

from fpdf import FPDF

from src.analyzer import MeetingAnalysis


def _sanitize_for_latin1(text: str) -> str:
    """Replace common Unicode punctuation with ASCII equivalents for standard PDF fonts."""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_to_txt(
    title: str,
    detected_language: str,
    translated_to_english: bool,
    analysis: MeetingAnalysis,
    transcript: str,
) -> str:
    """Format meeting results as a plain-text report."""
    lines = [
        f"AI MEETING ASSISTANT REPORT: {title}",
        "=" * 60,
        f"Detected Language: {detected_language}",
        f"Translated to English: {'Yes' if translated_to_english else 'No'}",
        "",
        "SUMMARY",
        "-" * 60,
        analysis.summary,
        "",
        "ACTION ITEMS",
        "-" * 60,
    ]
    if analysis.action_items:
        lines.extend(f"- {item}" for item in analysis.action_items)
    else:
        lines.append("None identified.")

    lines.extend(["", "KEY DECISIONS", "-" * 60])
    if analysis.key_decisions:
        lines.extend(f"- {decision}" for decision in analysis.key_decisions)
    else:
        lines.append("None identified.")

    lines.extend(["", "FULL TRANSCRIPT", "-" * 60, transcript, ""])
    return "\n".join(lines)


def export_to_pdf(
    title: str,
    detected_language: str,
    translated_to_english: bool,
    analysis: MeetingAnalysis,
    transcript: str,
) -> bytes:
    """Render meeting results as a PDF document and return raw bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_heading(heading: str) -> None:
        pdf.set_font("Helvetica", "B", 13)
        pdf.ln(3)
        pdf.cell(0, 8, _sanitize_for_latin1(heading), ln=True)
        pdf.set_font("Helvetica", "", 11)

    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, _sanitize_for_latin1(f"Meeting Report: {title}"))
    pdf.set_font("Helvetica", "I", 10)
    meta = (
        f"Detected Language: {detected_language} | "
        f"Translated to English: {'Yes' if translated_to_english else 'No'}"
    )
    pdf.cell(0, 7, _sanitize_for_latin1(meta), ln=True)

    write_heading("Summary")
    pdf.multi_cell(0, 6, _sanitize_for_latin1(analysis.summary))

    write_heading("Action Items")
    if analysis.action_items:
        for item in analysis.action_items:
            pdf.multi_cell(0, 6, _sanitize_for_latin1(f"- {item}"))
    else:
        pdf.multi_cell(0, 6, "None identified.")

    write_heading("Key Decisions")
    if analysis.key_decisions:
        for decision in analysis.key_decisions:
            pdf.multi_cell(0, 6, _sanitize_for_latin1(f"- {decision}"))
    else:
        pdf.multi_cell(0, 6, "None identified.")

    write_heading("Full Transcript")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, _sanitize_for_latin1(transcript))

    return bytes(pdf.output())
