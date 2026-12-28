#!/usr/bin/env python3
"""Build Applied Computing and Informatics submission documents."""

import re
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
MANUSCRIPT = ROOT / "ACI_Manuscript.md"
FIGURE = ROOT / "figures" / "Figure1_federated_rounds.jpg"
TABLE_WIDTHS = {
    "Table I": (1.85, 1.05, .9, .78, .89, .8),
    "Table II": (.55, 1.1, 1.54, 1.54, 1.54),
    "Table III": (1.33, .69, 1.02, .87, .72, 1.64),
    "Table IV": (.68, 1.43, .98, 1.0, .98, 1.2),
}


def set_run_font(run, size=12, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)


def set_paragraph_format(paragraph, size=12, bold=False, center=False, space_after=8, first_line=False):
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    if first_line:
        paragraph.paragraph_format.first_line_indent = Cm(0.75)
    for run in paragraph.runs:
        set_run_font(run, size=size, bold=bold or run.bold, italic=run.italic)


def add_text(paragraph, text, size=12, bold=False, italic=False):
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return run


def add_markdown_paragraph(doc, text, size=12, bold=False, center=False, space_after=8):
    paragraph = doc.add_paragraph()
    parts = text.split("**")
    for index, part in enumerate(parts):
        if not part:
            continue
        add_text(paragraph, part, size=size, bold=bold or index % 2 == 1)
    set_paragraph_format(paragraph, size=size, bold=bold, center=center, space_after=space_after)
    return paragraph


def shade_cell(cell, color="D9E2F3"):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)


def set_cell_border(cell):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), "A4AFB8")
        borders.append(element)
    tc_pr.append(borders)


def add_table(doc, rows, label, layouts=TABLE_WIDTHS):
    widths = layouts[label]
    if any(len(row) != len(widths) for row in rows):
        raise ValueError(f"Column mismatch in {label}")
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for r_index, row in enumerate(rows):
        properties = table.rows[r_index]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if r_index == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for c_index, value in enumerate(row):
            cell = table.cell(r_index, c_index)
            cell.width = Inches(widths[c_index])
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.keep_with_next = r_index < len(rows) - 1
            run = paragraph.add_run(value)
            set_run_font(run, size=10, bold=(r_index == 0 or row[0] == "Total"))
            if rows[0][c_index] not in ("Beat group", "Symbols", "Dominant group", "Method", "Class"):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            set_cell_border(cell)
            if r_index == 0:
                shade_cell(cell, "E1E8EE")
            elif row[0] == "All" or (label == "Table III" and "Support" in rows[0] and (r_index - 1) // 3 % 2):
                shade_cell(cell, "F1F4F6")
    doc.add_paragraph()
    return table


def add_page_number(paragraph):
    run = paragraph.add_run()
    set_run_font(run, size=10)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def configure_document(doc):
    now = datetime.now(timezone.utc)
    doc.core_properties.created = now
    doc.core_properties.modified = now
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(paragraph)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.widow_control = True
    for style in ("Title", "Heading 1", "Heading 2", "Caption"):
        doc.styles[style].paragraph_format.keep_together = True
        doc.styles[style].paragraph_format.keep_with_next = style != "Caption"
    title_properties = doc.styles["Title"]._element.get_or_add_pPr()
    for border in title_properties.findall(qn("w:pBdr")):
        title_properties.remove(border)


def parse_table(lines, start):
    rows = []
    index = start
    while index < len(lines) and lines[index].startswith("|"):
        line = lines[index].strip()
        if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            index += 1
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)
        index += 1
    return rows, index


def heading(doc, text, style):
    p = doc.add_paragraph(style=style)
    size = {"Title": 16, "Heading 1": 14, "Heading 2": 12}[style]
    add_text(p, text, size=size, bold=style != "Heading 2", italic=style == "Heading 2")
    if style == "Title":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0 if style == "Title" else 12)
    p.paragraph_format.space_after = Pt(6)
    return p


def caption(doc, line):
    p = add_markdown_paragraph(doc, line, size=11)
    p.style = "Caption"
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = line.startswith("**Table")
    return p


def render(lines, separate=False, *, layouts=TABLE_WIDTHS, figure=FIGURE,
           alt_text="Mean accuracy and macro-F1 peak in round five and then decline."):
    doc, tables = Document(), Document()
    configure_document(doc)
    configure_document(tables)
    in_refs = False
    front = True
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        if not line:
            index += 1
            continue
        if line.startswith("# "):
            heading(doc, line[2:], "Title")
            doc.core_properties.title = line[2:]
        elif line.startswith("## "):
            in_refs = line == "## References"
            p = heading(doc, line[3:], "Heading 1")
            if line == "## Plain language summary" or in_refs:
                p.paragraph_format.page_break_before = True
                front = False
        elif line.startswith("### "):
            heading(doc, line[4:], "Heading 2")
        elif line.startswith("**Table "):
            label = line.split("**")[1].rstrip(".")
            if separate:
                marker = add_markdown_paragraph(doc, f"[Insert {label} here]", size=11, center=True)
                marker.paragraph_format.line_spacing = 1.0
                marker.runs[0].italic = True
            target = tables if separate else doc
            p = caption(target, line)
            if separate and len(tables.tables):
                p.paragraph_format.page_break_before = True
            index += 1
            while index < len(lines) and not lines[index].strip():
                index += 1
            rows, index = parse_table(lines, index)
            if not rows:
                raise ValueError(f"Missing {label}")
            add_table(target, rows, label, layouts)
            continue
        elif line.startswith("**Figure "):
            if not line.startswith("**Figure 1.**"):
                raise ValueError("Missing figure mapping")
            picture = doc.add_paragraph()
            picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture.paragraph_format.line_spacing = 1.0
            picture.paragraph_format.keep_with_next = True
            shape = picture.add_run().add_picture(str(figure), width=Inches(6.1))
            shape._inline.docPr.set("descr", alt_text)
            caption(doc, line)
        elif in_refs:
            p = add_markdown_paragraph(doc, line, size=11)
            p.paragraph_format.left_indent = Cm(.82)
            p.paragraph_format.first_line_indent = Cm(-.82)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_together = True
        else:
            p = add_markdown_paragraph(doc, line, size=11 if line.startswith("**Word count") else 12)
            if front:
                p.paragraph_format.line_spacing = 1.15
            if line.startswith("**") and not front:
                p.paragraph_format.keep_together = True
        index += 1
    return doc, tables


def word_count(doc):
    texts = [p.text for p in doc.paragraphs if not p.text.startswith("Word count:")]
    texts.extend(c.text for table in doc.tables for row in table.rows for c in row.cells)
    return sum(bool(re.search(r"\w", w)) for text in texts for w in text.split())


def build_manuscript():
    source = MANUSCRIPT.read_text(encoding="utf-8")
    complete, _ = render(source.splitlines())
    words = word_count(complete)
    estimate = words + 280 * (len(complete.tables) + len(complete.inline_shapes))
    count = (f"**Word count:** {words:,} words including tables, captions and references; "
             f"estimated submission length: {estimate:,} words.")
    if count not in source.splitlines():
        raise ValueError(f"Update the manuscript count to: {count}")
    main, tables = render(source.splitlines(), separate=True)
    complete.save(ROOT / "ACI_Complete_Review.docx")
    tables.save(ROOT / "ACI_Tables.docx")
    main.save(ROOT / "ACI_Manuscript_Anonymized.docx")
    return ROOT / "ACI_Complete_Review.docx"


def manuscript_title():
    return MANUSCRIPT.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ")


def compact_spacing(doc):
    for p in doc.paragraphs:
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(8)


def build_title_page():
    doc = Document()
    configure_document(doc)
    heading(doc, manuscript_title(), "Title")
    add_markdown_paragraph(doc, "Applied Computing and Informatics • Research article", center=True)
    heading(doc, "Author and correspondence", "Heading 1")
    add_markdown_paragraph(doc, "Abhisek Dhungel")
    add_markdown_paragraph(doc, "Affiliation: [Insert department, institution, city and country]")
    add_markdown_paragraph(doc, "Email: [Insert email]")
    add_markdown_paragraph(doc, "ORCID: [Insert ORCID]")
    heading(doc, "Declarations", "Heading 1")
    source = MANUSCRIPT.read_text(encoding="utf-8")
    for line in source.split("## Declarations")[1].split("## References")[0].splitlines():
        if line:
            add_markdown_paragraph(doc, line.replace(" (5)", ""))
    compact_spacing(doc)
    out = ROOT / "ACI_Title_Page.docx"
    doc.save(out)
    return out


def build_cover_letter():
    doc = Document()
    configure_document(doc)
    add_markdown_paragraph(doc, "[Insert date]", size=12)
    add_markdown_paragraph(doc, "Professor Hatim Aboalsamh")
    add_markdown_paragraph(doc, "Editor-in-Chief")
    add_markdown_paragraph(doc, "Applied Computing and Informatics")
    add_markdown_paragraph(doc, "Dear Professor Aboalsamh,")
    add_markdown_paragraph(
        doc,
        f"Please consider “{manuscript_title()}” for publication as a research article in Applied Computing and Informatics.",
    )
    add_markdown_paragraph(
        doc,
        "The study compares federated averaging, local-only training and centralized training on the same annotated ECG beats from all 48 MIT-BIH recordings. It examines how the choice of performance measure affects the evaluation of a shared classifier when the mix of beat types varies between recordings.",
    )
    add_markdown_paragraph(
        doc,
        "The federated classifier achieved 83.89% mean accuracy but did not correctly classify any beats in two of the five groups. The analysis relates these errors to performance on individual recordings. Because training and test windows overlap, the comparison is limited to known recordings and does not establish generalization to new patients.",
    )
    add_markdown_paragraph(
        doc,
        "The manuscript addresses the journal’s interests in applied machine learning and health informatics. The study uses publicly available, de-identified data. Author information is provided separately for double-anonymous review.",
    )
    add_markdown_paragraph(doc, "Thank you for considering this manuscript.")
    add_markdown_paragraph(doc, "Sincerely,")
    add_markdown_paragraph(doc, "Abhisek Dhungel")
    add_markdown_paragraph(doc, "[Insert affiliation]")
    add_markdown_paragraph(doc, "[Insert email]")
    compact_spacing(doc)
    out = ROOT / "ACI_Cover_Letter.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    print(build_manuscript())
    print(build_title_page())
    print(build_cover_letter())
