"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from openpyxl import load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font
from sklearn.metrics import average_precision_score, roc_auc_score


DESKTOP_ROOT = r"REPO_ROOT_PLACEHOLDER"
PAPER_DIR = os.path.join(DESKTOP_ROOT, "03论文~1")
TABLES_DIR = os.path.join(PAPER_DIR, "01_CUR~1")
FIG_DIR = os.path.join(PAPER_DIR, "02_CUR~1")
TMP_DIR = r"C:\Temp\bootstrap_ci_v1"
AIS_ROOT = r"SOURCE_RESULTS_ROOT_PLACEHOLDER"

B = 1000
RANDOM_STATE = 42
LLAMA_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)

EXPECTED = {
    "Anmarkrud_2022": 212,
    "Chan_CD011218": 14,
    "Theobald_2021": 240,
}


@dataclass
class PredictionSource:
    dataset: str
    method: str
    source_file: str
    label_col: str
    score_col: str
    record_id_col: str
    y: np.ndarray
    scores: np.ndarray
    record_ids: np.ndarray
    notes: str


LLAMA_FILES = {
    "Anmarkrud_2022": os.path.join(
        AIS_ROOT,
        "short_criteria_long4096",
        "Anmarkrud_2022",
        "C001",
        "outputs",
        "Anmarkrud_2022_long4096_C001",
        "llama_logreg_predictions.csv",
    ),
    "Chan_CD011218": os.path.join(
        AIS_ROOT,
        "short_criteria_long4096",
        "Chan_CD011218",
        "C001",
        "outputs",
        "CD011218_long4096_C001",
        "llama_logreg_predictions.csv",
    ),
    "Theobald_2021": os.path.join(
        AIS_ROOT,
        "short_criteria_long4096",
        "Theobald_2021",
        "C001",
        "outputs",
        "Theobald_2021_long4096_C001",
        "llama_logreg_predictions.csv",
    ),
}


def ensure_dirs():
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def normalize_binary_label(series: pd.Series, expected_include: int):
    s = series.dropna()
    # numeric 0/1
    unique = sorted(set(s.astype(str).str.strip().tolist()))
    notes = []
    try:
        nums = pd.to_numeric(s, errors="coerce")
        if nums.notna().all():
            vals = nums.astype(int)
            ones = int((vals == 1).sum())
            zeros = int((vals == 0).sum())
            if ones == expected_include:
                return (pd.to_numeric(series, errors="coerce").fillna(0).astype(int) == 1).astype(int).to_numpy(), "numeric_binary", notes
            if zeros == expected_include:
                return (pd.to_numeric(series, errors="coerce").fillna(0).astype(int) == 0).astype(int).to_numpy(), "numeric_binary_inverted", notes
    except Exception:
        pass
    mapping_pos = {"include", "included", "1", "true", "yes", "y", "positive"}
    mapping_neg = {"exclude", "excluded", "0", "false", "no", "n", "negative"}
    cleaned = series.astype(str).str.strip().str.lower()
    pos_count = int(cleaned.isin(mapping_pos).sum())
    neg_count = int(cleaned.isin(mapping_neg).sum())
    if pos_count == expected_include and (pos_count + neg_count) == len(series):
        return cleaned.isin(mapping_pos).astype(int).to_numpy(), "text_binary", notes
    raise ValueError(f"Could not infer label polarity; uniques={unique[:12]}")


def choose_column(columns, candidates):
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return ""


def load_llama_source(dataset):
    path = LLAMA_FILES[dataset]
    df = pd.read_csv(path)
    label_col = choose_column(df.columns, ["true_label", "label", "label_int", "y_true", "y"])
    score_col = choose_column(df.columns, ["score", "prob", "probability", "p_include", "pred_prob", "y_score", "y_prob", "include_prob", "prob_include"])
    record_id_col = choose_column(df.columns, ["record_id", "id", "index", "pmid", "study_id"])
    if not label_col or not score_col:
        raise ValueError("Missing label or score column in Llama prediction file")
    y, polarity, notes = normalize_binary_label(df[label_col], EXPECTED[dataset])
    rec_ids = df[record_id_col].to_numpy() if record_id_col else np.arange(len(df))
    extra = [f"label polarity={polarity}", "threshold sweep uses 0.00-1.00 step 0.01 grid to align with manuscript-style operating points"]
    return PredictionSource(
        dataset=dataset,
        method="Llama hidden-state probe",
        source_file=path,
        label_col=label_col,
        score_col=score_col,
        record_id_col=record_id_col or "",
        y=y.astype(int),
        scores=df[score_col].astype(float).to_numpy(),
        record_ids=np.asarray(rec_ids),
        notes="; ".join(extra + notes),
    )


def load_bm25_sources():
    path = os.path.join(TMP_DIR, "bm25_baseline_results_v3.xlsx")
    df = pd.read_excel(path, sheet_name="bm25_prediction_scores")
    out = {}
    for dataset, sub in df.groupby("dataset"):
        if dataset not in EXPECTED:
            continue
        label_col = choose_column(sub.columns, ["true_label", "label", "label_int", "y_true", "y"])
        score_col = choose_column(sub.columns, ["bm25_score", "score", "prob", "probability", "pred_prob"])
        record_id_col = choose_column(sub.columns, ["record_id", "id", "index", "pmid", "study_id"])
        if not label_col or not score_col:
            raise ValueError(f"Missing label or score column in BM25 prediction sheet for {dataset}")
        y, polarity, notes = normalize_binary_label(sub[label_col], EXPECTED[dataset])
        rec_ids = sub[record_id_col].to_numpy() if record_id_col else np.arange(len(sub))
        out[dataset] = PredictionSource(
            dataset=dataset,
            method="BM25 lexical baseline",
            source_file=path + "::bm25_prediction_scores",
            label_col=label_col,
            score_col=score_col,
            record_id_col=record_id_col or "",
            y=y.astype(int),
            scores=sub[score_col].astype(float).to_numpy(),
            record_ids=np.asarray(rec_ids),
            notes="; ".join([f"label polarity={polarity}", "threshold sweep uses unique score thresholds for BM25 because scores are not bounded to 0-1"] + notes),
        )
    return out


def metric_core(y, scores, thresholds=None):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    pos = int(y.sum())
    neg = int(n - pos)
    auroc = np.nan
    ap = np.nan
    if pos > 0 and neg > 0:
        try:
            auroc = float(roc_auc_score(y, scores))
        except Exception:
            auroc = np.nan
        try:
            ap = float(average_precision_score(y, scores))
        except Exception:
            ap = np.nan
    thr_df = threshold_sweep(y, scores, thresholds=thresholds)
    w95_row = best_operating_point(thr_df, 0.95)
    w99_row = best_operating_point(thr_df, 0.99)
    return {
        "AUROC": auroc,
        "AP": ap,
        "WSS95": float(w95_row["WSS95"]) if w95_row is not None and pd.notna(w95_row["WSS95"]) else np.nan,
        "WSS99": float(w99_row["WSS99"]) if w99_row is not None and pd.notna(w99_row["WSS99"]) else np.nan,
    }


def threshold_sweep(y, scores, thresholds=None):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    pos = int(y.sum())
    neg = int(n - pos)
    order = np.argsort(scores)
    s = scores[order]
    ys = y[order]
    suffix_pos = np.zeros(n + 1, dtype=int)
    suffix_pos[:-1] = np.cumsum(ys[::-1])[::-1]
    if thresholds is None:
        thr = np.unique(scores)
        thr = np.sort(thr)
    else:
        thr = np.asarray(thresholds, dtype=float)
    rows = []
    for t in thr:
        idx = int(np.searchsorted(s, t, side="left"))
        tp = int(suffix_pos[idx])
        pred_include = n - idx
        fp = int(pred_include - tp)
        fn = int(pos - tp)
        tn = int(neg - fp)
        recall = tp / pos if pos > 0 else np.nan
        precision = tp / pred_include if pred_include > 0 else np.nan
        specificity = tn / neg if neg > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if (precision == precision and recall == recall and (precision + recall) > 0) else np.nan
        work_saved_rate = (tn + fn) / n if n > 0 else np.nan
        rows.append(
            {
                "threshold": float(t),
                "recall": float(recall) if recall == recall else np.nan,
                "precision": float(precision) if precision == precision else np.nan,
                "specificity": float(specificity) if specificity == specificity else np.nan,
                "f1": float(f1) if f1 == f1 else np.nan,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "n_samples": n,
                "n_include": pos,
                "n_exclude": neg,
                "work_saved_rate": float(work_saved_rate) if work_saved_rate == work_saved_rate else np.nan,
                "WSS95": float(work_saved_rate - 0.05) if recall == recall and recall >= 0.95 else np.nan,
                "WSS99": float(work_saved_rate - 0.01) if recall == recall and recall >= 0.99 else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.sort_values("threshold", ascending=False, inplace=True, ignore_index=True)
    return out


def best_operating_point(df, recall_target):
    col = "WSS95" if recall_target == 0.95 else "WSS99"
    sub = df[df["recall"] >= recall_target].copy()
    if sub.empty:
        return None
    idx = sub["work_saved_rate"].idxmax()
    return sub.loc[idx]


def bootstrap_metrics(source: PredictionSource, thresholds=None, B=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    observed = metric_core(source.y, source.scores, thresholds=thresholds)
    rows = []
    for b in range(1, B + 1):
        idx = rng.integers(0, len(source.y), size=len(source.y))
        yb = source.y[idx]
        sb = source.scores[idx]
        mets = metric_core(yb, sb, thresholds=thresholds)
        rows.append(
            {
                "dataset": source.dataset,
                "method": source.method,
                "bootstrap_id": b,
                "AUROC": mets["AUROC"],
                "AP": mets["AP"],
                "WSS95": mets["WSS95"],
                "WSS99": mets["WSS99"],
                "n_include_resampled": int(yb.sum()),
                "n_exclude_resampled": int(len(yb) - yb.sum()),
            }
        )
    return observed, pd.DataFrame(rows)


def ci_from_series(series):
    s = pd.Series(series).dropna()
    if s.empty:
        return np.nan, np.nan, 0
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), int(len(s))


def parse_reference_tables():
    main_path = os.path.join(TMP_DIR, "manuscript_main_tables_v2_with_bm25.xlsx")
    xl = pd.ExcelFile(main_path)
    main_df = pd.read_excel(main_path, sheet_name="main_high_recall_results")
    refs = {}
    for _, r in main_df.iterrows():
        refs[(r["dataset"], "Llama hidden-state probe")] = {"WSS95": float(r["WSS95"]), "WSS99": float(r["WSS99"])}
    if "baseline_comparison" in xl.sheet_names:
        base = pd.read_excel(main_path, sheet_name="baseline_comparison")
        for _, r in base.iterrows():
            refs[(r["dataset"], "BM25 lexical baseline")] = {"WSS95": float(r["BM25_WSS95"]), "WSS99": float(r["BM25_WSS99"])}
    elif "table_baseline_ready" in xl.sheet_names:
        base = pd.read_excel(main_path, sheet_name="table_baseline_ready")
        for _, r in base.iterrows():
            refs[(r["Dataset"], "BM25 lexical baseline")] = {"WSS95": float(r["BM25 WSS@95"]), "WSS99": np.nan}
    return refs


def apply_formatting(path):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.font = Font(bold=True)
        headers = [c.value for c in ws[1]]
        for j, header in enumerate(headers, start=1):
            if header is None:
                continue
            for i in range(2, ws.max_row + 1):
                cell = ws.cell(i, j)
                h = str(header)
                if "prevalence" in h.lower():
                    cell.number_format = "0.0%"
                elif any(x in h for x in ["n_samples", "n_include", "n_exclude", "bootstrap_id", "rows", "observed_include", "_n_valid_bootstrap"]):
                    cell.number_format = "0"
                elif any(x in h for x in ["AUROC", "AP", "WSS", "ci_", "delta_", "threshold"]):
                    cell.number_format = "0.000"
        headers_map = {str(v): idx + 1 for idx, v in enumerate(headers)}
        for target in ["metric_WSS95_observed", "metric_AUROC_observed"]:
            if target in headers_map and ws.max_row >= 2:
                col = headers_map[target]
                rng = f"{ws.cell(2, col).coordinate}:{ws.cell(ws.max_row, col).coordinate}"
                ws.conditional_formatting.add(
                    rng,
                    ColorScaleRule(
                        start_type="min",
                        start_color="F8696B",
                        mid_type="percentile",
                        mid_value=50,
                        mid_color="FFEB84",
                        end_type="max",
                        end_color="63BE7B",
                    ),
                )
    wb.save(path)


def draw_ci_figure(summary_df, metric_col, lo_col, hi_col, title, out_png, out_svg, y_min=0.0, y_max=1.0):
    datasets = ["Anmarkrud_2022", "Chan_CD011218", "Theobald_2021"]
    methods = ["Llama hidden-state probe", "BM25 lexical baseline"]
    colors = {
        "Llama hidden-state probe": "#3E6AA8",
        "BM25 lexical baseline": "#9A9A9A",
    }
    width, height = 1200, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 70, 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    font = ImageFont.load_default()
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((width // 2 - 120, 20), title, fill="black", font=font)
    x0, y0 = margin_left, margin_top
    x1, y1 = margin_left + plot_w, margin_top + plot_h
    draw.line((x0, y0, x0, y1), fill="black", width=2)
    draw.line((x0, y1, x1, y1), fill="black", width=2)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18">{title}</text>',
        f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="black" stroke-width="2"/>',
        f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="black" stroke-width="2"/>',
    ]

    def ypix(v):
        vv = min(max(v, y_min), y_max)
        return y1 - (vv - y_min) / (y_max - y_min) * plot_h

    for tick in np.linspace(y_min, y_max, 6):
        yp = ypix(float(tick))
        draw.line((x0 - 4, yp, x0, yp), fill="black", width=1)
        draw.text((10, yp - 6), f"{tick:.1f}", fill="black", font=font)
        svg.append(f'<line x1="{x0-4}" y1="{yp:.1f}" x2="{x0}" y2="{yp:.1f}" stroke="black"/>')
        svg.append(f'<text x="10" y="{yp+4:.1f}" font-size="11">{tick:.1f}</text>')

    group_space = plot_w / len(datasets)
    offset = 28
    for i, ds in enumerate(datasets):
        cx = x0 + group_space * (i + 0.5)
        draw.text((cx - 45, y1 + 30), ds, fill="black", font=font)
        svg.append(f'<text x="{cx:.1f}" y="{y1+42}" text-anchor="middle" font-size="12">{ds}</text>')
        for j, method in enumerate(methods):
            row = summary_df[(summary_df["dataset"] == ds) & (summary_df["method"] == method)]
            if row.empty:
                continue
            row = row.iloc[0]
            obs = float(row[metric_col])
            lo = float(row[lo_col]) if pd.notna(row[lo_col]) else np.nan
            hi = float(row[hi_col]) if pd.notna(row[hi_col]) else np.nan
            xx = cx + (-offset if j == 0 else offset)
            yp = ypix(obs)
            color = colors[method]
            if lo == lo and hi == hi:
                ylo = ypix(lo)
                yhi = ypix(hi)
                draw.line((xx, ylo, xx, yhi), fill=color, width=3)
                draw.line((xx - 8, ylo, xx + 8, ylo), fill=color, width=3)
                draw.line((xx - 8, yhi, xx + 8, yhi), fill=color, width=3)
                svg.append(f'<line x1="{xx}" y1="{ylo:.1f}" x2="{xx}" y2="{yhi:.1f}" stroke="{color}" stroke-width="3"/>')
                svg.append(f'<line x1="{xx-8}" y1="{ylo:.1f}" x2="{xx+8}" y2="{ylo:.1f}" stroke="{color}" stroke-width="3"/>')
                svg.append(f'<line x1="{xx-8}" y1="{yhi:.1f}" x2="{xx+8}" y2="{yhi:.1f}" stroke="{color}" stroke-width="3"/>')
            draw.ellipse((xx - 6, yp - 6, xx + 6, yp + 6), fill=color, outline=color)
            draw.text((xx - 12, yp - 22), f"{obs:.3f}", fill=color, font=font)
            svg.append(f'<circle cx="{xx}" cy="{yp:.1f}" r="6" fill="{color}"/>')
            svg.append(f'<text x="{xx}" y="{yp-12:.1f}" text-anchor="middle" font-size="11" fill="{color}">{obs:.3f}</text>')

    # legend
    legend_y = height - 28
    lx = margin_left
    for method in methods:
        color = colors[method]
        draw.rectangle((lx, legend_y - 8, lx + 16, legend_y + 8), fill=color, outline=color)
        draw.text((lx + 24, legend_y - 8), method, fill="black", font=font)
        svg.append(f'<rect x="{lx}" y="{legend_y-8}" width="16" height="16" fill="{color}"/>')
        svg.append(f'<text x="{lx+24}" y="{legend_y+4}" font-size="12">{method}</text>')
        lx += 250

    svg.append("</svg>")
    img.save(out_png)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def main():
    ensure_dirs()
    missing_rows = []
    audit_rows = []
    summary_rows = []
    dist_rows = []
    observed_rows = []
    refs = parse_reference_tables()

    sources = []
    # Llama
    for dataset in EXPECTED:
        try:
            src = load_llama_source(dataset)
            sources.append((src, LLAMA_GRID))
            audit_rows.append(
                {
                    "dataset": dataset,
                    "method": src.method,
                    "source_file": src.source_file,
                    "label_col": src.label_col,
                    "score_col": src.score_col,
                    "record_id_col": src.record_id_col,
                    "rows": len(src.y),
                    "observed_include": int(src.y.sum()),
                    "status": "ok",
                    "notes": src.notes,
                }
            )
        except Exception as exc:
            missing_rows.append({"dataset": dataset, "method": "Llama hidden-state probe", "missing_item": "prediction file parse", "reason": str(exc), "notes": ""})
    # BM25
    try:
        bm25_map = load_bm25_sources()
        for dataset in EXPECTED:
            if dataset not in bm25_map:
                missing_rows.append({"dataset": dataset, "method": "BM25 lexical baseline", "missing_item": "dataset rows", "reason": "dataset absent from bm25_prediction_scores", "notes": ""})
                continue
            src = bm25_map[dataset]
            sources.append((src, None))
            audit_rows.append(
                {
                    "dataset": dataset,
                    "method": src.method,
                    "source_file": src.source_file,
                    "label_col": src.label_col,
                    "score_col": src.score_col,
                    "record_id_col": src.record_id_col,
                    "rows": len(src.y),
                    "observed_include": int(src.y.sum()),
                    "status": "ok",
                    "notes": src.notes,
                }
            )
    except Exception as exc:
        for dataset in EXPECTED:
            missing_rows.append({"dataset": dataset, "method": "BM25 lexical baseline", "missing_item": "bm25 workbook parse", "reason": str(exc), "notes": ""})

    for src, thresholds in sources:
        observed, boot_df = bootstrap_metrics(src, thresholds=thresholds, B=B, random_state=RANDOM_STATE)
        dist_rows.append(boot_df)
        ref = refs.get((src.dataset, src.method), {})
        delta95 = observed["WSS95"] - ref["WSS95"] if "WSS95" in ref and pd.notna(ref["WSS95"]) and pd.notna(observed["WSS95"]) else np.nan
        delta99 = observed["WSS99"] - ref["WSS99"] if "WSS99" in ref and pd.notna(ref["WSS99"]) and pd.notna(observed["WSS99"]) else np.nan
        note = ""
        if (delta95 == delta95 and abs(delta95) > 1e-9) or (delta99 == delta99 and abs(delta99) > 1e-9):
            note = "Observed metric from prediction-level recomputation differs slightly from manuscript table, likely due to threshold grid / source file / rounding. Manuscript table remains source of primary reported estimate."
        observed_rows.append(
            {
                "dataset": src.dataset,
                "method": src.method,
                "observed_AUROC_from_prediction_file": observed["AUROC"],
                "observed_AP_from_prediction_file": observed["AP"],
                "observed_WSS95_from_prediction_file": observed["WSS95"],
                "observed_WSS99_from_prediction_file": observed["WSS99"],
                "reference_WSS95_from_main_table_if_available": ref.get("WSS95", np.nan),
                "reference_WSS99_from_main_table_if_available": ref.get("WSS99", np.nan),
                "delta_WSS95_observed_minus_reference": delta95,
                "delta_WSS99_observed_minus_reference": delta99,
                "notes": note,
            }
        )
        au_lo, au_hi, au_n = ci_from_series(boot_df["AUROC"])
        ap_lo, ap_hi, ap_n = ci_from_series(boot_df["AP"])
        w95_lo, w95_hi, w95_n = ci_from_series(boot_df["WSS95"])
        w99_lo, w99_hi, w99_n = ci_from_series(boot_df["WSS99"])
        summary_rows.append(
            {
                "dataset": src.dataset,
                "method": src.method,
                "n_samples": len(src.y),
                "n_include": int(src.y.sum()),
                "n_exclude": int(len(src.y) - src.y.sum()),
                "metric_AUROC_observed": observed["AUROC"],
                "metric_AUROC_ci_lower": au_lo,
                "metric_AUROC_ci_upper": au_hi,
                "metric_AUROC_n_valid_bootstrap": au_n,
                "metric_AP_observed": observed["AP"],
                "metric_AP_ci_lower": ap_lo,
                "metric_AP_ci_upper": ap_hi,
                "metric_AP_n_valid_bootstrap": ap_n,
                "metric_WSS95_observed": observed["WSS95"],
                "metric_WSS95_ci_lower": w95_lo,
                "metric_WSS95_ci_upper": w95_hi,
                "metric_WSS95_n_valid_bootstrap": w95_n,
                "metric_WSS99_observed": observed["WSS99"],
                "metric_WSS99_ci_lower": w99_lo,
                "metric_WSS99_ci_upper": w99_hi,
                "metric_WSS99_n_valid_bootstrap": w99_n,
                "B_requested": B,
                "notes": src.notes + (("; " + note) if note else ""),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    dist_df = pd.concat(dist_rows, ignore_index=True) if dist_rows else pd.DataFrame(columns=["dataset", "method", "bootstrap_id", "AUROC", "AP", "WSS95", "WSS99", "n_include_resampled", "n_exclude_resampled"])
    observed_df = pd.DataFrame(observed_rows)
    audit_df = pd.DataFrame(audit_rows)
    missing_df = pd.DataFrame(missing_rows)

    out_xlsx_tmp = os.path.join(TMP_DIR, "bootstrap_ci_results_v1.xlsx")
    with pd.ExcelWriter(out_xlsx_tmp, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="bootstrap_ci_summary", index=False)
        dist_df.to_excel(writer, sheet_name="bootstrap_distribution", index=False)
        observed_df.to_excel(writer, sheet_name="observed_metric_check", index=False)
        audit_df.to_excel(writer, sheet_name="input_file_audit", index=False)
        missing_df.to_excel(writer, sheet_name="missing_inputs", index=False)
    apply_formatting(out_xlsx_tmp)

    fig10_png = os.path.join(TMP_DIR, "figure10_bootstrap_ci_wss95.png")
    fig10_svg = os.path.join(TMP_DIR, "figure10_bootstrap_ci_wss95.svg")
    fig11_png = os.path.join(TMP_DIR, "figure11_bootstrap_ci_auroc.png")
    fig11_svg = os.path.join(TMP_DIR, "figure11_bootstrap_ci_auroc.svg")
    if not summary_df.empty:
        draw_ci_figure(summary_df, "metric_WSS95_observed", "metric_WSS95_ci_lower", "metric_WSS95_ci_upper", "Bootstrap 95% CI for WSS@95", fig10_png, fig10_svg, y_min=0.0, y_max=1.0)
        draw_ci_figure(summary_df, "metric_AUROC_observed", "metric_AUROC_ci_lower", "metric_AUROC_ci_upper", "Bootstrap 95% CI for AUROC", fig11_png, fig11_svg, y_min=0.0, y_max=1.0)

    # copy to final unicode paths via shell later; print machine-readable summary
    print(f"XLSX={out_xlsx_tmp}")
    print(f"FIG10={fig10_png}")
    print(f"FIG11={fig11_png}")
    print(f"SUMMARY_ROWS={len(summary_df)}")
    for _, r in summary_df.iterrows():
        print(
            f"ROW::{r['dataset']}::{r['method']}::WSS95={r['metric_WSS95_observed']:.6f}|CI95={r['metric_WSS95_ci_lower']:.6f},{r['metric_WSS95_ci_upper']:.6f}|AUROC={r['metric_AUROC_observed']:.6f}|CI_AUROC={r['metric_AUROC_ci_lower']:.6f},{r['metric_AUROC_ci_upper']:.6f}|valid_AUROC={int(r['metric_AUROC_n_valid_bootstrap'])}|valid_AP={int(r['metric_AP_n_valid_bootstrap'])}"
        )
    if not observed_df.empty:
        for _, r in observed_df.iterrows():
            print(
                f"OBSCHK::{r['dataset']}::{r['method']}::delta95={r['delta_WSS95_observed_minus_reference']}::delta99={r['delta_WSS99_observed_minus_reference']}"
            )


if __name__ == "__main__":
    main()
