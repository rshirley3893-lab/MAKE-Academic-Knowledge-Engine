from __future__ import annotations

import base64
import io
import re
import struct
import unicodedata
from dataclasses import dataclass
from typing import Any

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF


_UNICODE_MAP = {
    # Hyphens, dashes & minus signs (eliminates single?core, micro?processors)
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
    "\u2212": "-",
    "\u00ad": "",
    # Unicode spaces (eliminates die?[1], [1,?3])
    "\u00a0": " ",
    "\u2000": " ",
    "\u2001": " ",
    "\u2002": " ",
    "\u2003": " ",
    "\u2004": " ",
    "\u2005": " ",
    "\u2006": " ",
    "\u2007": " ",
    "\u2008": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
    "\u205f": " ",
    "\u3000": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    # Quotes & punctuation
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u2022": "*",
    "\u00b7": "*",
    "\u22c5": "*",
    # Arrows & math symbols
    "\u2192": "->",
    "\u2190": "<-",
    "\u2194": "<->",
    "\u21d2": "=>",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u2248": "~=",
    "\u221e": "infinity",
    "\u00d7": "x",
    "\u00b1": "+/-",
    "\u2200": "for all ",
    "\u2203": "exists ",
    "\u2208": " in ",
    "\u2211": "Sum",
    "\u222b": "Integral",
    "\u221a": "sqrt",
    # Greek letters
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u0394": "Delta",
    "\u03b5": "epsilon",
    "\u03b8": "theta",
    "\u03bb": "lambda",
    "\u03bc": "mu",
    "\u03c0": "pi",
    "\u03c3": "sigma",
    "\u03a3": "Sigma",
    "\u03c4": "tau",
    "\u03c9": "omega",
    "\u03a9": "Omega",
    # Box drawing for ASCII block diagrams
    "\u250c": "+",
    "\u2510": "+",
    "\u2514": "+",
    "\u2518": "+",
    "\u2500": "-",
    "\u2502": "|",
    "\u251c": "+",
    "\u2524": "+",
    "\u252c": "+",
    "\u2534": "+",
    "\u253c": "+",
    "\u25bc": "v",
    "\u25b6": ">",
}

_LATEX_SYMBOLS = (
    (r"\rightarrow", " -> "),
    (r"\Rightarrow", " => "),
    (r"\leftarrow", " <- "),
    (r"\leftrightarrow", " <-> "),
    (r"\to", " -> "),
    (r"\infty", "infinity"),
    (r"\cdot", " * "),
    (r"\times", " x "),
    (r"\pm", " +/- "),
    (r"\leq", " <= "),
    (r"\le", " <= "),
    (r"\geq", " >= "),
    (r"\ge", " >= "),
    (r"\neq", " != "),
    (r"\approx", " ~= "),
    (r"\forall", "for all "),
    (r"\exists", "exists "),
    (r"\in", " in "),
    (r"\notin", " not in "),
    (r"\subset", " subset "),
    (r"\subseteq", " subseteq "),
    (r"\quad", "   "),
    (r"\qquad", "     "),
    (r"\,", " "),
    (r"\;", " "),
    (r"\!", ""),
    (r"\left", ""),
    (r"\right", ""),
    (r"\alpha", "alpha"),
    (r"\beta", "beta"),
    (r"\gamma", "gamma"),
    (r"\delta", "delta"),
    (r"\Delta", "Delta"),
    (r"\theta", "theta"),
    (r"\lambda", "lambda"),
    (r"\mu", "mu"),
    (r"\pi", "pi"),
    (r"\sigma", "sigma"),
    (r"\Sigma", "Sigma"),
    (r"\omega", "omega"),
    (r"\Omega", "Omega"),
    (r"\sum", "Sum"),
    (r"\prod", "Prod"),
    (r"\int", "Integral"),
    (r"\log", "log"),
    (r"\ln", "ln"),
    (r"\max", "max"),
    (r"\min", "min"),
)


def _extract_braced(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : idx], idx + 1
    return None


def _replace_latex_fracs(expr: str) -> str:
    while True:
        pos = expr.find(r"\frac")
        if pos == -1:
            pos = expr.find(r"\dfrac")
            cmd_len = 6
        else:
            cmd_len = 5
        if pos == -1:
            break
        cur = pos + cmd_len
        while cur < len(expr) and expr[cur].isspace():
            cur += 1
        num_res = _extract_braced(expr, cur)
        if not num_res:
            break
        num, cur = num_res
        while cur < len(expr) and expr[cur].isspace():
            cur += 1
        den_res = _extract_braced(expr, cur)
        if not den_res:
            break
        den, end = den_res

        num_clean = _replace_latex_fracs(num).strip()
        den_clean = _replace_latex_fracs(den).strip()
        if any(op in num_clean for op in ("+", "-", "/", " ")) and not (
            num_clean.startswith("(") and num_clean.endswith(")")
        ):
            num_clean = f"({num_clean})"
        if any(op in den_clean for op in ("+", "-", "/", " ")) and not (
            den_clean.startswith("(") and den_clean.endswith(")")
        ):
            den_clean = f"({den_clean})"
        expr = expr[:pos] + f"{num_clean} / {den_clean}" + expr[end:]
    return expr


def _unwrap_latex_cmds(expr: str) -> str:
    wrappers = (
        r"\boxed",
        r"\text",
        r"\textbf",
        r"\textit",
        r"\mathbf",
        r"\mathrm",
        r"\mathit",
        r"\mathcal",
        r"\operatorname",
    )
    changed = True
    while changed:
        changed = False
        for cmd in wrappers:
            pos = expr.find(cmd + "{")
            if pos != -1:
                res = _extract_braced(expr, pos + len(cmd))
                if res:
                    inner, end = res
                    expr = expr[:pos] + inner + expr[end:]
                    changed = True
        pos = expr.find(r"\sqrt{")
        if pos != -1:
            res = _extract_braced(expr, pos + 5)
            if res:
                inner, end = res
                expr = expr[:pos] + f"sqrt({inner})" + expr[end:]
                changed = True
        pos = expr.find(r"\tag{")
        if pos != -1:
            res = _extract_braced(expr, pos + 4)
            if res:
                inner, end = res
                expr = expr[:pos] + f"   (Eq. {inner})" + expr[end:]
                changed = True
    return expr


def _format_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = _unwrap_latex_cmds(s)
    s = _replace_latex_fracs(s)
    s = re.sub(r"\\sum_\{([^}]+)\}\^\{([^}]+)\}", r"Sum(\1 to \2) ", s)
    s = re.sub(r"\\int_\{([^}]+)\}\^\{([^}]+)\}", r"Integral(\1 to \2) ", s)
    s = re.sub(r"\\lim_\{([^}]+)\}", r"lim(\1) ", s)

    for cmd, repl in _LATEX_SYMBOLS:
        s = re.sub(re.escape(cmd) + r"(?![a-zA-Z])", repl, s)

    # Simplify _{X} and ^{X} into readable subscripts/superscripts
    s = re.sub(r"_\{([A-Za-z0-9,+-]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([A-Za-z0-9,+-]+)\}", r"^\1", s)
    s = s.replace(r"\%", "%").replace(r"\_", "_")
    s = re.sub(r" {2,}", " ", s).strip()
    return s


def _clean_inline_math(text: str) -> str:
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: _format_latex_expr(m.group(1)), text)
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: _format_latex_expr(m.group(1)), text)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: _format_latex_expr(m.group(1)), text)
    text = re.sub(
        r"(?<!\\)\$(?!\s)((?:\\.|[^$\n])+?)(?<!\s)\$(?!\d)",
        lambda m: _format_latex_expr(m.group(1)),
        text,
    )
    return text


def _normalize_unicode(text: str) -> str:
    for src, dst in _UNICODE_MAP.items():
        text = text.replace(src, dst)
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _UNICODE_MAP.items():
        text = text.replace(src, dst)
    return text


def _safe_latin1(text: str) -> str:
    text = _normalize_unicode(text)
    return text.encode("latin-1", "ignore").decode("latin-1")


def _strip_inline_md(text: str) -> str:
    text = _clean_inline_math(text)
    text = re.sub(r"\\([\$%&\#_])", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return _normalize_unicode(text)


def _decode_png_data_url(data_url: str | None) -> bytes | None:
    if not data_url:
        return None
    raw = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        return base64.b64decode(raw)
    except Exception:
        return None


@dataclass
class _Block:
    kind: str  # heading | paragraph | bullet | numbered | table | code | mermaid | equation
    level: int = 0
    text: str = ""
    rows: list[list[str]] | None = None
    diagram_index: int = -1


def _parse_markdown_blocks(content: str) -> list[_Block]:
    blocks: list[_Block] = []
    lines = content.splitlines()
    i = 0
    mermaid_idx = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Fenced code / Mermaid / ASCII block diagrams
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            if lang == "mermaid":
                blocks.append(_Block(kind="mermaid", text="\n".join(code_lines), diagram_index=mermaid_idx))
                mermaid_idx += 1
            else:
                blocks.append(_Block(kind="code", text="\n".join(code_lines)))
            continue

        # Standalone display math equations ($$...$$ or \[...\])
        if (stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4) or (
            stripped.startswith(r"\[") and stripped.endswith(r"\]") and len(stripped) > 4
        ):
            inner = stripped[2:-2]
            blocks.append(_Block(kind="equation", text=_normalize_unicode(_format_latex_expr(inner))))
            i += 1
            continue

        if stripped in ("$$", r"\["):
            end_tok = "$$" if stripped == "$$" else r"\]"
            eq_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != end_tok:
                eq_lines.append(lines[i].strip())
                i += 1
            i += 1
            blocks.append(
                _Block(kind="equation", text=_normalize_unicode(_format_latex_expr(" ".join(eq_lines))))
            )
            continue

        # Markdown pipe tables
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[i + 1])
        ):
            table_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_line = lines[i].strip().strip("|")
                cells = [_strip_inline_md(c.strip()) for c in row_line.split("|")]
                table_rows.append(cells)
                i += 1
            if len(table_rows) >= 2:
                table_rows.pop(1)
            if table_rows:
                max_cols = max(len(r) for r in table_rows)
                norm_rows = [r + [""] * (max_cols - len(r)) for r in table_rows]
                blocks.append(_Block(kind="table", rows=norm_rows))
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            lvl = min(len(heading_match.group(1)), 4)
            blocks.append(_Block(kind="heading", level=lvl, text=_strip_inline_md(heading_match.group(2))))
        elif stripped.startswith(("- ", "* ")):
            blocks.append(_Block(kind="bullet", text=_normalize_unicode(_clean_inline_math(stripped[2:]))))
        elif re.match(r"^\d+\.\s+", stripped):
            blocks.append(
                _Block(
                    kind="numbered",
                    text=_normalize_unicode(_clean_inline_math(re.sub(r"^\d+\.\s+", "", stripped))),
                )
            )
        else:
            blocks.append(_Block(kind="paragraph", text=_normalize_unicode(_clean_inline_math(stripped))))
        i += 1

    return blocks


def _dedupe_leading_h1(title: str, blocks: list[_Block]) -> tuple[str, list[_Block]]:
    """Avoid printing the document title twice when Markdown begins with # Title."""
    if blocks and blocks[0].kind == "heading" and blocks[0].level == 1:
        return blocks[0].text, blocks[1:]
    return _normalize_unicode(title), blocks


def _add_formatted_docx_runs(paragraph: Any, text: str) -> None:
    for part in re.split(r"(\*\*.*?\*\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2].replace("`", ""))
            run.bold = True
        else:
            paragraph.add_run(part.replace("`", ""))


def export_markdown(
    title: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
) -> bytes:
    parts = [f"# {title}\n\n{content.strip()}"]
    if citations:
        ref_lines = ["\n\n---\n\n## References"]
        for c in citations:
            ref_lines.append(
                f"- **[{c['index']}]** {c['doc_title']} — *{c['section_title']}* ({c['page_label']})"
            )
        parts.append("\n".join(ref_lines))
    return ("\n".join(parts) + "\n").encode("utf-8")


def export_docx(
    title: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    diagrams: list[str | None] | None = None,
) -> bytes:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    blocks = _parse_markdown_blocks(content)
    doc_title, blocks = _dedupe_leading_h1(title, blocks)
    doc.add_heading(doc_title, level=0)
    diagram_list = diagrams or []

    for blk in blocks:
        if blk.kind == "heading":
            doc.add_heading(blk.text, level=min(blk.level, 3))
        elif blk.kind == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_docx_runs(p, blk.text)
        elif blk.kind == "numbered":
            p = doc.add_paragraph(style="List Number")
            _add_formatted_docx_runs(p, blk.text)
        elif blk.kind == "paragraph":
            p = doc.add_paragraph()
            _add_formatted_docx_runs(p, blk.text)
        elif blk.kind == "equation":
            p = doc.add_paragraph()
            p.alignment = 1  # Center
            run = p.add_run(blk.text)
            run.font.name = "Cambria Math"
            run.font.size = Pt(11)
            run.bold = True
        elif blk.kind == "table" and blk.rows:
            tbl = doc.add_table(rows=len(blk.rows), cols=len(blk.rows[0]))
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(blk.rows):
                for c_idx, val in enumerate(row):
                    cell = tbl.cell(r_idx, c_idx)
                    cell.text = val
                    if r_idx == 0:
                        for para in cell.paragraphs:
                            for run in para.runs:
                                run.bold = True
            doc.add_paragraph()
        elif blk.kind == "mermaid":
            png_bytes = (
                _decode_png_data_url(diagram_list[blk.diagram_index])
                if 0 <= blk.diagram_index < len(diagram_list)
                else None
            )
            if png_bytes:
                doc.add_picture(io.BytesIO(png_bytes), width=Inches(6.0))
                doc.add_paragraph()
            else:
                p = doc.add_paragraph()
                run = p.add_run(_normalize_unicode(blk.text))
                run.font.name = "Consolas"
                run.font.size = Pt(9)
        elif blk.kind == "code":
            p = doc.add_paragraph()
            run = p.add_run(_normalize_unicode(blk.text))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(30, 30, 30)

    if citations:
        doc.add_heading("References", level=1)
        for c in citations:
            doc.add_paragraph(
                f"[{c['index']}] {c['doc_title']} — {c['section_title']} ({c['page_label']})",
                style="List Bullet",
            )

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class _AcademicPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")
        self.set_text_color(10, 10, 10)


def _png_dimensions(png_bytes: bytes) -> tuple[int, int] | None:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", png_bytes[16:24])
    return None


def export_pdf(
    title: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    diagrams: list[str | None] | None = None,
) -> bytes:
    pdf = _AcademicPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()
    usable_w = pdf.w - pdf.l_margin - pdf.r_margin
    diagram_list = diagrams or []

    blocks = _parse_markdown_blocks(content)
    doc_title, blocks = _dedupe_leading_h1(title, blocks)

    # Document Title Header
    pdf.set_font("Helvetica", "B", 16.5)
    pdf.multi_cell(usable_w, 8.5, _safe_latin1(doc_title))
    pdf.set_draw_color(20, 20, 20)
    pdf.line(pdf.l_margin, pdf.get_y() + 1.5, pdf.w - pdf.r_margin, pdf.get_y() + 1.5)
    pdf.ln(5.5)

    for blk in blocks:
        if blk.kind == "heading":
            sizes = {1: 14, 2: 12.5, 3: 11.5, 4: 10.8}
            pdf.ln(3 if blk.level <= 2 else 1.5)
            pdf.set_font("Helvetica", "B", sizes.get(blk.level, 10.8))
            pdf.multi_cell(usable_w, 7.0, _safe_latin1(blk.text), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)

        elif blk.kind in ("bullet", "numbered"):
            pdf.set_font("Helvetica", "", 10.5)
            prefix = "  *  " if blk.kind == "bullet" else "  -  "
            pdf.multi_cell(usable_w, 5.8, _safe_latin1(prefix + _strip_inline_md(blk.text)))
            pdf.ln(0.8)

        elif blk.kind == "paragraph":
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(usable_w, 5.8, _safe_latin1(_strip_inline_md(blk.text)))
            pdf.ln(2)

        elif blk.kind == "equation":
            pdf.ln(1)
            pdf.set_fill_color(245, 246, 248)
            pdf.set_font("Courier", "B", 9.8)
            pdf.multi_cell(usable_w, 6.5, _safe_latin1(blk.text), fill=True, align="C")
            pdf.ln(2.5)

        elif blk.kind == "table" and blk.rows:
            pdf.ln(1.5)
            pdf.set_font("Helvetica", "", 9.2)
            pdf.set_draw_color(200, 200, 200)
            try:
                with pdf.table(
                    borders_layout="ALL",
                    cell_fill_color=(245, 246, 248),
                    cell_fill_mode="ROWS",
                    line_height=5.5,
                    text_align="LEFT",
                ) as table:
                    for row in blk.rows:
                        t_row = table.row()
                        for cell in row:
                            t_row.cell(_safe_latin1(cell))
            except Exception:
                for row in blk.rows:
                    pdf.multi_cell(usable_w, 5.2, _safe_latin1(" | ".join(row)))
            pdf.ln(3)

        elif blk.kind == "mermaid":
            png_bytes = (
                _decode_png_data_url(diagram_list[blk.diagram_index])
                if 0 <= blk.diagram_index < len(diagram_list)
                else None
            )
            if png_bytes:
                max_w = usable_w - 8
                usable_h = pdf.h - pdf.t_margin - pdf.b_margin - 12
                remaining_h = (pdf.h - pdf.b_margin - 10) - pdf.get_y()

                dims = _png_dimensions(png_bytes)
                if dims and dims[0] > 0 and dims[1] > 0:
                    pw, ph = dims
                    # If little vertical room remains, start cleanly on a new page
                    if remaining_h < 75:
                        pdf.add_page()
                        remaining_h = usable_h
                    max_h = min(remaining_h, usable_h * 0.78)
                    scale = min(max_w / pw, max_h / ph)
                    draw_w, draw_h = pw * scale, ph * scale
                    x_pos = pdf.l_margin + (usable_w - draw_w) / 2.0
                    pdf.ln(2)
                    pdf.image(io.BytesIO(png_bytes), x=x_pos, w=draw_w, h=draw_h)
                    pdf.ln(4)
                else:
                    if remaining_h < 80:
                        pdf.add_page()
                    pdf.image(io.BytesIO(png_bytes), x=pdf.l_margin + 4, w=max_w)
                    pdf.ln(4)
            else:
                pdf.set_fill_color(246, 247, 249)
                pdf.set_font("Courier", "", 8.5)
                pdf.multi_cell(usable_w, 4.6, _safe_latin1(blk.text), fill=True, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2.5)

        elif blk.kind == "code":
            pdf.set_fill_color(246, 247, 249)
            pdf.set_font("Courier", "", 8.5)
            pdf.multi_cell(usable_w, 4.6, _safe_latin1(blk.text), fill=True)
            pdf.ln(2.5)

    if citations:
        pdf.ln(4)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12.5)
        pdf.multi_cell(usable_w, 7.5, "References", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 9.5)
        for c in citations:
            ref = _safe_latin1(
                f"[{c['index']}] {c['doc_title']} - {c['section_title']} ({c['page_label']})"
            )
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(usable_w, 5.2, ref, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(0.8)

    return bytes(pdf.output())
