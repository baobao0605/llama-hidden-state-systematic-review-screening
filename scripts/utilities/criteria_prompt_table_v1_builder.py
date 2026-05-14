"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import os
from copy import deepcopy
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font


TMP_DIR = Path(r"C:\Temp\criteria_prompt_v1")
OUT_TABLE_TMP = TMP_DIR / "criteria_prompt_table_v1.xlsx"
OUT_DOC_TMP = TMP_DIR / "supplementary_hidden_state_analysis_v5_EN.docx"
OUT_SUMMARY_TMP = TMP_DIR / "criteria_prompt_table_v1_summary.md"

FINAL_TABLE = Path(r"REPO_ROOT_PLACEHOLDER\03论文工作区\01_current_tables\criteria_prompt_table_v1.xlsx")
FINAL_DOC = Path(r"REPO_ROOT_PLACEHOLDER\03论文工作区\mainpaper\supplementary_hidden_state_analysis_v5_EN.docx")
FINAL_SUMMARY = Path(r"REPO_ROOT_PLACEHOLDER\03论文工作区\mainpaper\criteria_prompt_table_v1_summary.md")

SRC_DOC = TMP_DIR / "supp_v4.docx"

SEARCH_ROOTS = [
    r"MODEL_WORKDIR_PLACEHOLDER\templates",
    r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019",
    r"SOURCE_DATA_ROOT_PLACEHOLDER",
]

PROMPTS = [
    {
        "expected_prompt": "anmarkrud_short_criteria.txt",
        "dataset": "Anmarkrud_2022",
        "prompt_type": "short criteria",
        "preferred": [
            r"MODEL_WORKDIR_PLACEHOLDER\templates\education_psych_screening_2024\anmarkrud_short_criteria.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\short_criteria_long4096\Anmarkrud_2022\template\anmarkrud_short_criteria.txt",
        ],
        "prompt_source": "AI-assisted, researcher-curated concise criteria summary",
        "used_in_main_analysis": "yes",
        "used_in_ablation": "yes",
        "notes": "",
    },
    {
        "expected_prompt": "theobald_short_criteria.txt",
        "dataset": "Theobald_2021",
        "prompt_type": "short criteria",
        "preferred": [
            r"MODEL_WORKDIR_PLACEHOLDER\templates\education_psych_screening_2024\theobald_short_criteria.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\short_criteria_long4096\Theobald_2021\template\theobald_short_criteria.txt",
        ],
        "prompt_source": "AI-assisted, researcher-curated concise criteria summary",
        "used_in_main_analysis": "yes",
        "used_in_ablation": "yes",
        "notes": "",
    },
    {
        "expected_prompt": "chan_review_title_abstract_with_criteria.txt",
        "dataset": "Chan_CD011218",
        "prompt_type": "short criteria",
        "preferred": [
            r"MODEL_WORKDIR_PLACEHOLDER\templates\chan_2024\chan_review_title_abstract_with_criteria.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\short_criteria_long4096\Chan_CD011218\template\chan_review_title_abstract_with_criteria.txt",
        ],
        "prompt_source": "AI-assisted, researcher-curated concise criteria summary",
        "used_in_main_analysis": "yes",
        "used_in_ablation": "yes",
        "notes": "",
    },
    {
        "expected_prompt": "anmarkrud_full_criteria.txt",
        "dataset": "Anmarkrud_2022",
        "prompt_type": "full criteria",
        "preferred": [
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\long_criteria_full_criteria_long4096\Anmarkrud_2022\template\anmarkrud_full_criteria.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\04_按实验阶段整理\04_full_criteria_long4096_A100\03_Anmarkrud_2022\Anmarkrud_2022_full_criteria_long4096_C0p01\templates\education_psych_screening_2024\anmarkrud_full_criteria.txt",
        ],
        "prompt_source": "manually structured from review-specific reported eligibility criteria",
        "used_in_main_analysis": "no",
        "used_in_ablation": "yes",
        "notes": "",
    },
    {
        "expected_prompt": "theobald_full_criteria_v2.txt",
        "dataset": "Theobald_2021",
        "prompt_type": "full criteria",
        "preferred": [
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\long_criteria_full_criteria_long4096\Theobald_2021_v2\template\theobald_full_criteria_v2.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\04_按实验阶段整理\04_full_criteria_long4096_A100\02_Theobald_2021_v2_FINAL\Theobald_2021_full_criteria_v2_long4096_C0p01_FINAL\templates\education_psych_screening_2024\theobald_full_criteria_v2.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\extra_exploratory\Theobald_2021_full_criteria_v1\template\theobald_full_criteria.txt",
        ],
        "prompt_source": "manually structured from review-specific reported eligibility criteria",
        "used_in_main_analysis": "no",
        "used_in_ablation": "yes",
        "notes": "revised v2 prompt used for formal full-criteria ablation",
    },
    {
        "expected_prompt": "chan_full_criteria.txt",
        "dataset": "Chan_CD011218",
        "prompt_type": "full criteria",
        "preferred": [
            r"SOURCE_DATA_ROOT_PLACEHOLDER\05_AutoDL原始ZIP备份\ais\AIScreening_all_results_organized_20260512_124019\long_criteria_full_criteria_long4096\Chan_CD011218\template\chan_full_criteria.txt",
            r"SOURCE_DATA_ROOT_PLACEHOLDER\04_按实验阶段整理\04_full_criteria_long4096_A100\04_Chan_CD011218\Chan_CD011218_full_criteria_long4096_C0p01_C1p0\templates\chan_2024\chan_full_criteria.txt",
        ],
        "prompt_source": "manually structured from review-specific reported eligibility criteria",
        "used_in_main_analysis": "no",
        "used_in_ablation": "yes",
        "notes": "",
    },
]


def read_text_file(path: str) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            return Path(path).read_text(encoding=enc)
        except Exception:
            continue
    return Path(path).read_bytes().decode("utf-8", errors="replace")


def compact_excerpt(text: str, limit: int = 320) -> str:
    comp = " ".join(text.replace("\ufeff", "").split())
    if len(comp) <= limit:
        return comp
    return comp[: limit - 3].rstrip() + "..."


def find_candidates(filename: str):
    found = []
    for root in SEARCH_ROOTS:
        if not os.path.exists(root):
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.lower() == filename.lower():
                    found.append(os.path.join(dp, fn))
    return found


def choose_file(spec, candidates):
    for pref in spec["preferred"]:
        for c in candidates:
            if os.path.normcase(c) == os.path.normcase(pref):
                return c
    if spec["expected_prompt"] == "theobald_full_criteria_v2.txt":
        for c in candidates:
            if c.lower().endswith("theobald_full_criteria_v2.txt"):
                return c
        for c in candidates:
            if c.lower().endswith("theobald_full_criteria.txt"):
                return c
    return candidates[0] if candidates else ""


def build_prompt_tables():
    criteria_rows = []
    audit_rows = []
    missing_rows = []
    selected_paths = {}
    for spec in PROMPTS:
        candidates = find_candidates(spec["expected_prompt"])
        # add Theobald v1 fallback candidates to audit when v2 target
        if spec["expected_prompt"] == "theobald_full_criteria_v2.txt":
            candidates += [c for c in find_candidates("theobald_full_criteria.txt") if c not in candidates]
        selected = choose_file(spec, candidates)
        status = "found" if selected else "missing"
        notes = spec["notes"]
        if selected and spec["dataset"] == "Theobald_2021" and spec["prompt_type"] == "full criteria":
            if selected.lower().endswith("theobald_full_criteria_v2.txt"):
                notes = (notes + "; " if notes else "") + "selected v2 file"
            else:
                notes = (notes + "; " if notes else "") + "v2 not found; fell back to v1"
        audit_rows.append(
            {
                "expected_prompt": spec["expected_prompt"],
                "dataset": spec["dataset"],
                "prompt_type": spec["prompt_type"],
                "candidate_files_found": "\n".join(candidates) if candidates else "",
                "selected_file": selected,
                "found_status": status,
                "notes": notes,
            }
        )
        if not selected:
            missing_rows.append(
                {
                    "dataset": spec["dataset"],
                    "prompt_type": spec["prompt_type"],
                    "expected_filename": spec["expected_prompt"],
                    "searched_roots": "\n".join(SEARCH_ROOTS),
                    "reason": "No matching file found",
                    "notes": spec["notes"],
                }
            )
            continue
        text = read_text_file(selected).replace("\ufeff", "").strip()
        criteria_rows.append(
            {
                "dataset": spec["dataset"],
                "prompt_type": spec["prompt_type"],
                "prompt_source": spec["prompt_source"],
                "used_in_main_analysis": spec["used_in_main_analysis"],
                "used_in_ablation": spec["used_in_ablation"],
                "source_file": selected,
                "prompt_text": text,
                "notes": notes,
            }
        )
        selected_paths[(spec["dataset"], spec["prompt_type"])] = selected
    return (
        pd.DataFrame(criteria_rows),
        pd.DataFrame(audit_rows),
        pd.DataFrame(missing_rows),
        selected_paths,
    )


def format_workbook(path: Path):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for c in ws[1]:
            c.font = Font(bold=True)
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top")
        if ws.title == "criteria_prompts":
            headers = [c.value for c in ws[1]]
            if "prompt_text" in headers:
                col = headers.index("prompt_text") + 1
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, col).alignment = Alignment(wrap_text=True, vertical="top")
                ws.column_dimensions[ws.cell(1, col).column_letter].width = 90
            if "source_file" in headers:
                col = headers.index("source_file") + 1
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, col).alignment = Alignment(wrap_text=True, vertical="top")
                ws.column_dimensions[ws.cell(1, col).column_letter].width = 50
            widths = {"A": 18, "B": 16, "C": 38, "D": 16, "E": 16, "H": 28}
            for k, v in widths.items():
                ws.column_dimensions[k].width = v
        elif ws.title == "file_audit":
            for col_letter in ["A", "B", "C"]:
                ws.column_dimensions[col_letter].width = 22
            for col_letter in ["D", "E"]:
                ws.column_dimensions[col_letter].width = 55
            for col_letter in ["F", "G"]:
                ws.column_dimensions[col_letter].width = 18
            for col_letter in ["D", "E", "G"]:
                for r in range(2, ws.max_row + 1):
                    ws[f"{col_letter}{r}"].alignment = Alignment(wrap_text=True, vertical="top")
        elif ws.title == "missing_prompts":
            for col_letter, width in {"A": 18, "B": 16, "C": 28, "D": 40, "E": 24, "F": 24}.items():
                ws.column_dimensions[col_letter].width = width
            for col_letter in ["D", "F"]:
                for r in range(2, ws.max_row + 1):
                    ws[f"{col_letter}{r}"].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def insert_paragraph_after(paragraph, text="", style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = paragraph._parent.add_paragraph()
    new_para._p = new_p
    if text:
        run = new_para.add_run(text)
        run.font.size = Pt(11)
    if style:
        new_para.style = style
    return new_para


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def add_word_section(doc: Document, criteria_df: pd.DataFrame):
    paragraphs = doc.paragraphs
    anchor_idx = None
    for i, p in enumerate(paragraphs):
        if p.text.strip() == "S2. Feature and prediction file audit":
            anchor_idx = i
            break
    if anchor_idx is None:
        anchor_idx = 6
    anchor = paragraphs[anchor_idx - 1] if anchor_idx > 0 else paragraphs[0]

    heading = insert_paragraph_after(anchor, "S1.2 Criteria prompts used for hidden-state extraction")
    heading.style = "Heading 1" if "Heading 1" in [s.name for s in doc.styles] else heading.style

    expl = insert_paragraph_after(
        heading,
        "The exact criteria prompts used for hidden-state extraction are reported below to support reproducibility. Short criteria prompts were AI-assisted, researcher-curated concise summaries of the intended screening criteria and were used only as task-conditioning context, not as outcome labels. Full-criteria prompts were manually structured from review-specific reported eligibility criteria and were used in ablation experiments.",
    )
    expl.style = "Normal"

    note = insert_paragraph_after(
        expl,
        "Supplementary Table S1a. Criteria prompts used for hidden-state extraction. Full prompt text is provided in criteria_prompt_table_v1.xlsx; the table below shows source files and prompt excerpts for readability.",
    )
    note.style = "Normal"
    if note.runs:
        note.runs[0].bold = True

    table = doc.add_table(rows=1, cols=7)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    headers = [
        "Dataset",
        "Prompt type",
        "Prompt source",
        "Used in main analysis?",
        "Used in ablation?",
        "Source file",
        "Prompt excerpt",
    ]
    for cell, text in zip(hdr, headers):
        cell.text = text
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_repeat_table_header(table.rows[0])

    for _, r in criteria_df.iterrows():
        row = table.add_row().cells
        values = [
            r["dataset"],
            r["prompt_type"],
            r["prompt_source"],
            r["used_in_main_analysis"],
            r["used_in_ablation"],
            Path(r["source_file"]).name,
            compact_excerpt(r["prompt_text"], 180),
        ]
        for cell, value in zip(row, values):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)

    # insert table after note
    tbl_element = table._tbl
    note._p.addnext(tbl_element)


def build_supplement(criteria_df: pd.DataFrame):
    doc = Document(str(SRC_DOC))
    add_word_section(doc, criteria_df)
    doc.save(str(OUT_DOC_TMP))


def build_summary(criteria_df, audit_df, missing_df, selected_paths):
    lines = [
        "# Criteria Prompt Table v1 Summary",
        "",
        f"- Prompt files found: `{len(criteria_df)}`",
        f"- All 6 prompts found: `{len(criteria_df) == 6}`",
    ]
    ordered = [
        ("Anmarkrud_2022", "short criteria"),
        ("Theobald_2021", "short criteria"),
        ("Chan_CD011218", "short criteria"),
        ("Anmarkrud_2022", "full criteria"),
        ("Theobald_2021", "full criteria"),
        ("Chan_CD011218", "full criteria"),
    ]
    for ds, pt in ordered:
        lines.append(f"- `{ds} | {pt}` source_file: `{selected_paths.get((ds, pt), '')}`")
    theobald_path = selected_paths.get(("Theobald_2021", "full criteria"), "")
    lines.append(f"- Theobald full criteria used v2: `{theobald_path.lower().endswith('theobald_full_criteria_v2.txt')}`")
    lines.append(f"- criteria_prompt_table_v1.xlsx created: `{OUT_TABLE_TMP.exists()}`")
    lines.append(f"- supplementary_hidden_state_analysis_v5_EN.docx created: `{OUT_DOC_TMP.exists()}`")
    lines.append(f"- Missing prompt present: `{not missing_df.empty}`")
    if not missing_df.empty:
        for _, r in missing_df.iterrows():
            lines.append(f"- Missing: `{r['dataset']} | {r['prompt_type']} | {r['expected_filename']}`")
    OUT_SUMMARY_TMP.write_text("\n".join(lines), encoding="utf-8")


def main():
    criteria_df, audit_df, missing_df, selected_paths = build_prompt_tables()
    with pd.ExcelWriter(OUT_TABLE_TMP, engine="openpyxl") as writer:
        criteria_df.to_excel(writer, sheet_name="criteria_prompts", index=False)
        audit_df.to_excel(writer, sheet_name="file_audit", index=False)
        missing_df.to_excel(writer, sheet_name="missing_prompts", index=False)
    format_workbook(OUT_TABLE_TMP)
    build_supplement(criteria_df)
    build_summary(criteria_df, audit_df, missing_df, selected_paths)
    print(f"XLSX={OUT_TABLE_TMP}")
    print(f"DOCX={OUT_DOC_TMP}")
    print(f"SUMMARY={OUT_SUMMARY_TMP}")
    print(f"FOUND={len(criteria_df)}")
    for _, r in criteria_df.iterrows():
        print(f"PROMPT::{r['dataset']}::{r['prompt_type']}::{r['source_file']}")
    print(f"THEOBALD_V2={selected_paths.get(('Theobald_2021', 'full criteria'), '').lower().endswith('theobald_full_criteria_v2.txt')}")


if __name__ == "__main__":
    main()
