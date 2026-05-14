"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import os
import math
import random
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.formatting.rule import ColorScaleRule
from PIL import Image, ImageDraw, ImageFont


ROOT = r"REPO_ROOT_PLACEHOLDER"
AIS_ROOT = r"SOURCE_RESULTS_ROOT_PLACEHOLDER"


EXPECTED = {
    "Anmarkrud_2022": {"n": 2502, "include": 212, "exclude": 2290},
    "Chan_CD011218": {"n": 690, "include": 14, "exclude": 676},
    "Theobald_2021": {"n": 518, "include": 240, "exclude": 278},
}


def find_file(root: str, filename: str):
    for rr, _, fs in os.walk(root):
        if filename in fs:
            return os.path.join(rr, filename)
    return None


def get_font(size=16, bold=False):
    cands = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in cands:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_svg(lines, path, w, h):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">\n')
        f.write("\n".join(lines))
        f.write("\n</svg>")


def normalize_dataset(x):
    s = str(x).strip().lower()
    if "anmarkrud" in s:
        return "Anmarkrud_2022"
    if "cd011218" in s or "chan" in s:
        return "Chan_CD011218"
    if "theobald" in s:
        return "Theobald_2021"
    return str(x)


def label_to_int(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return 1 if float(v) >= 0.5 else 0
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "include", "included", "in"}:
        return 1
    if s in {"0", "false", "no", "n", "exclude", "excluded", "out"}:
        return 0
    if "include" in s and "exclude" not in s:
        return 1
    if "exclude" in s:
        return 0
    return np.nan


def auroc_manual(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = pos.sum()
    n_neg = neg.sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    sum_pos = ranks[pos].sum()
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def ap_manual(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_pos = (y_true == 1).sum()
    if n_pos == 0:
        return np.nan
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = 0
    precs = []
    for i, val in enumerate(yt, start=1):
        if val == 1:
            tp += 1
            precs.append(tp / i)
    return float(np.mean(precs)) if precs else np.nan


def threshold_metrics(df, score_col="score", label_col="true_label", threshold=0.5):
    pred = (df[score_col].to_numpy() >= threshold).astype(int)
    true = df[label_col].to_numpy().astype(int)
    tp = int(((pred == 1) & (true == 1)).sum())
    fp = int(((pred == 1) & (true == 0)).sum())
    tn = int(((pred == 0) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum())
    n = len(df)
    n_inc = int((true == 1).sum())
    n_exc = int((true == 0).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    f1 = (
        2 * precision * recall / (precision + recall)
        if pd.notna(precision) and pd.notna(recall) and (precision + recall) > 0
        else np.nan
    )
    wsr = (tn + fn) / n if n > 0 else np.nan
    wss95 = (wsr - 0.05) if pd.notna(recall) and recall >= 0.95 else np.nan
    wss99 = (wsr - 0.01) if pd.notna(recall) and recall >= 0.99 else np.nan
    acc = (tp + tn) / n if n > 0 else np.nan
    return {
        "threshold": threshold,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "f1": f1,
        "accuracy": acc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n_samples": n,
        "n_include": n_inc,
        "n_exclude": n_exc,
        "work_saved_rate": wsr,
        "WSS95": wss95,
        "WSS99": wss99,
    }


def threshold_sweep(df, score_col="score", label_col="true_label"):
    thresholds = np.sort(df[score_col].dropna().unique())[::-1]
    rows = [threshold_metrics(df, score_col, label_col, float(t)) for t in thresholds]
    return pd.DataFrame(rows)


def pick_best(df, cond_fn):
    cand = df[cond_fn(df)].copy()
    if cand.empty:
        return None
    cand = cand.sort_values(["work_saved_rate", "recall", "precision"], ascending=[False, False, False])
    return cand.iloc[0]


def score_sep_stats(df, score_col):
    d = df.dropna(subset=[score_col, "true_label"]).copy()
    if d.empty:
        return None
    d["true_label"] = d["true_label"].astype(int)
    inc = d[d["true_label"] == 1][score_col].astype(float)
    exc = d[d["true_label"] == 0][score_col].astype(float)
    med_exc = exc.median() if len(exc) else np.nan
    overlap = float((inc < med_exc).mean()) if len(inc) and pd.notna(med_exc) else np.nan
    return {
        "n_samples": int(len(d)),
        "n_include": int(len(inc)),
        "n_exclude": int(len(exc)),
        "include_score_median": float(inc.median()) if len(inc) else np.nan,
        "exclude_score_median": float(exc.median()) if len(exc) else np.nan,
        "include_score_mean": float(inc.mean()) if len(inc) else np.nan,
        "exclude_score_mean": float(exc.mean()) if len(exc) else np.nan,
        "score_gap_mean": float(inc.mean() - exc.mean()) if len(inc) and len(exc) else np.nan,
        "score_gap_median": float(inc.median() - exc.median()) if len(inc) and len(exc) else np.nan,
        "AUROC": float(auroc_manual(d["true_label"], d[score_col])) if d["true_label"].nunique() == 2 else np.nan,
        "AP": float(ap_manual(d["true_label"], d[score_col])) if (d["true_label"] == 1).sum() > 0 else np.nan,
        "overlap_fraction_simple": overlap,
        "score_iqr_include": float(inc.quantile(0.75) - inc.quantile(0.25)) if len(inc) else np.nan,
        "score_iqr_exclude": float(exc.quantile(0.75) - exc.quantile(0.25)) if len(exc) else np.nan,
    }


def pearson(a, b):
    if len(a) < 2:
        return np.nan
    return float(pd.Series(a).corr(pd.Series(b), method="pearson"))


def spearman(a, b):
    if len(a) < 2:
        return np.nan
    ar = pd.Series(a).rank(method="average")
    br = pd.Series(b).rank(method="average")
    return float(ar.corr(br, method="pearson"))


def cosine_distance(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return np.nan
    return 1.0 - float(np.dot(a, b) / (na * nb))


def row_dists(X, c):
    return np.sqrt(((X - c) ** 2).sum(axis=1))


def pca_2d(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:2].T
    ev = (S ** 2) / max(1, X.shape[0] - 1)
    evr = ev / ev.sum() if ev.sum() > 0 else np.zeros_like(ev)
    return coords, evr[:2]


def fig4_bar(df, png_path, svg_path):
    W, H = 1200, 760
    mL, mR, mT, mB = 120, 70, 110, 170
    pw, ph = W - mL - mR, H - mT - mB
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ft, fk, fv, fl = get_font(34, True), get_font(18), get_font(18), get_font(17)
    d.text((mL, 24), "Observed WSS@95 relative to theoretical dataset ceiling", fill="black", font=ft)
    for t in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = mT + (1 - t) * ph
        d.line([(mL, y), (W - mR, y)], fill="#DDD", width=1)
        d.text((mL - 55, y - 10), f"{t:.1f}", fill="black", font=fk)
    d.line([(mL, mT), (mL, H - mB)], fill="black", width=2)
    d.line([(mL, H - mB), (W - mR, H - mB)], fill="black", width=2)
    labels = df["dataset"].tolist()
    slot = pw / max(1, len(labels))
    group_w = min(220, slot * 0.7)
    bw = group_w / 2.4
    colors = ["#7A9E7E", "#4C72B0"]
    for i, (_, r) in enumerate(df.iterrows()):
        cx = mL + slot * (i + 0.5)
        vals = [float(r["theoretical_max_WSS95"]), float(r["observed_WSS95"])]
        offs = [-bw * 0.8, bw * 0.2]
        for j, v in enumerate(vals):
            x1 = cx + offs[j] - bw / 2
            x2 = x1 + bw
            y = mT + (1 - v) * ph
            d.rectangle([(x1, y), (x2, H - mB)], fill=colors[j], outline="black", width=1)
            d.text((x1, y - 22), f"{v:.3f}", fill="black", font=fv)
        tw = d.textlength(labels[i], font=fk)
        d.text((cx - tw / 2, H - mB + 12), labels[i], fill="black", font=fk)
    lx, ly = mL, H - 120
    legends = [("theoretical max WSS@95", colors[0]), ("observed Llama WSS@95", colors[1])]
    for i, (lab, col) in enumerate(legends):
        d.rectangle([(lx, ly + i * 24), (lx + 18, ly + 16 + i * 24)], fill=col, outline="black", width=1)
        d.text((lx + 26, ly - 2 + i * 24), lab, fill="black", font=fl)
    img.save(png_path)

    lines = [
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{mL}" y="46" font-size="34" font-family="Arial" font-weight="700">Observed WSS@95 relative to theoretical dataset ceiling</text>',
    ]
    for t in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = mT + (1 - t) * ph
        lines.append(f'<line x1="{mL}" y1="{y:.1f}" x2="{W-mR}" y2="{y:.1f}" stroke="#DDD" stroke-width="1"/>')
        lines.append(f'<text x="{mL-55}" y="{y+6:.1f}" font-size="18" font-family="Arial">{t:.1f}</text>')
    lines.append(f'<line x1="{mL}" y1="{mT}" x2="{mL}" y2="{H-mB}" stroke="black" stroke-width="2"/>')
    lines.append(f'<line x1="{mL}" y1="{H-mB}" x2="{W-mR}" y2="{H-mB}" stroke="black" stroke-width="2"/>')
    for i, (_, r) in enumerate(df.iterrows()):
        cx = mL + slot * (i + 0.5)
        vals = [float(r["theoretical_max_WSS95"]), float(r["observed_WSS95"])]
        offs = [-bw * 0.8, bw * 0.2]
        for j, v in enumerate(vals):
            x1 = cx + offs[j] - bw / 2
            y = mT + (1 - v) * ph
            lines.append(f'<rect x="{x1:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{(H-mB-y):.1f}" fill="{colors[j]}" stroke="black" stroke-width="1"/>')
            lines.append(f'<text x="{x1:.1f}" y="{y-6:.1f}" font-size="18" font-family="Arial">{v:.3f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-mB+32}" text-anchor="middle" font-size="18" font-family="Arial">{r["dataset"]}</text>')
    save_svg(lines, svg_path, W, H)


def five_num(s):
    s = np.asarray(list(s), dtype=float)
    return np.nanmin(s), np.nanquantile(s, 0.25), np.nanmedian(s), np.nanquantile(s, 0.75), np.nanmax(s)


def fig5_boxplot(score_dfs, png_path, svg_path):
    W, H = 1400, 820
    mL, mR, mT, mB = 120, 70, 110, 180
    pw, ph = W - mL - mR, H - mT - mB
    all_scores = []
    for _, df in score_dfs.items():
        all_scores.extend(df["score"].tolist())
    ymin, ymax = float(min(all_scores)), float(max(all_scores))
    if ymin == ymax:
        ymin -= 0.1
        ymax += 0.1
    pad = (ymax - ymin) * 0.05
    ymin -= pad
    ymax += pad

    def ymap(v):
        return mT + (ymax - v) / (ymax - ymin) * ph

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ft, fk, fl = get_font(32, True), get_font(18), get_font(17)
    d.text((mL, 24), "Llama score separation by true label", fill="black", font=ft)
    ticks = np.linspace(ymin, ymax, 6)
    for t in ticks:
        y = ymap(t)
        d.line([(mL, y), (W - mR, y)], fill="#DDD", width=1)
        d.text((mL - 70, y - 10), f"{t:.2f}", fill="black", font=fk)
    d.line([(mL, mT), (mL, H - mB)], fill="black", width=2)
    d.line([(mL, H - mB), (W - mR, H - mB)], fill="black", width=2)
    labels = list(score_dfs.keys())
    slot = pw / max(1, len(labels))
    bw = min(90, slot * 0.22)
    colors = {0: "#C44E52", 1: "#55A868"}
    for i, ds in enumerate(labels):
        cx = mL + slot * (i + 0.5)
        for label in [0, 1]:
            vals = score_dfs[ds][score_dfs[ds]["true_label"] == label]["score"].dropna()
            if vals.empty:
                continue
            mn, q1, med, q3, mx = five_num(vals)
            xc = cx + (-bw * 0.8 if label == 0 else bw * 0.8)
            yq1, yq3, ymed, ymn, ymx = ymap(q1), ymap(q3), ymap(med), ymap(mn), ymap(mx)
            d.line([(xc, ymn), (xc, yq1)], fill="black", width=2)
            d.line([(xc, yq3), (xc, ymx)], fill="black", width=2)
            d.rectangle([(xc - bw / 2, yq3), (xc + bw / 2, yq1)], fill=colors[label], outline="black", width=1)
            d.line([(xc - bw / 2, ymed), (xc + bw / 2, ymed)], fill="black", width=2)
        tw = d.textlength(ds, font=fk)
        d.text((cx - tw / 2, H - mB + 12), ds, fill="black", font=fk)
    lx, ly = mL, H - 120
    for i, (lab, col) in enumerate([("EXCLUDE", colors[0]), ("INCLUDE", colors[1])]):
        d.rectangle([(lx, ly + i * 24), (lx + 18, ly + 16 + i * 24)], fill=col, outline="black", width=1)
        d.text((lx + 26, ly - 2 + i * 24), lab, fill="black", font=fl)
    img.save(png_path)

    lines = [
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{mL}" y="46" font-size="32" font-family="Arial" font-weight="700">Llama score separation by true label</text>',
    ]
    for t in ticks:
        y = ymap(t)
        lines.append(f'<line x1="{mL}" y1="{y:.1f}" x2="{W-mR}" y2="{y:.1f}" stroke="#DDD" stroke-width="1"/>')
        lines.append(f'<text x="{mL-70}" y="{y+6:.1f}" font-size="18" font-family="Arial">{t:.2f}</text>')
    lines.append(f'<line x1="{mL}" y1="{mT}" x2="{mL}" y2="{H-mB}" stroke="black" stroke-width="2"/>')
    lines.append(f'<line x1="{mL}" y1="{H-mB}" x2="{W-mR}" y2="{H-mB}" stroke="black" stroke-width="2"/>')
    for i, ds in enumerate(labels):
        cx = mL + slot * (i + 0.5)
        for label in [0, 1]:
            vals = score_dfs[ds][score_dfs[ds]["true_label"] == label]["score"].dropna()
            if vals.empty:
                continue
            mn, q1, med, q3, mx = five_num(vals)
            xc = cx + (-bw * 0.8 if label == 0 else bw * 0.8)
            yq1, yq3, ymed, ymn, ymx = ymap(q1), ymap(q3), ymap(med), ymap(mn), ymap(mx)
            lines.append(f'<line x1="{xc:.1f}" y1="{ymn:.1f}" x2="{xc:.1f}" y2="{yq1:.1f}" stroke="black" stroke-width="2"/>')
            lines.append(f'<line x1="{xc:.1f}" y1="{yq3:.1f}" x2="{xc:.1f}" y2="{ymx:.1f}" stroke="black" stroke-width="2"/>')
            lines.append(f'<rect x="{xc-bw/2:.1f}" y="{yq3:.1f}" width="{bw:.1f}" height="{(yq1-yq3):.1f}" fill="{colors[label]}" stroke="black" stroke-width="1"/>')
            lines.append(f'<line x1="{xc-bw/2:.1f}" y1="{ymed:.1f}" x2="{xc+bw/2:.1f}" y2="{ymed:.1f}" stroke="black" stroke-width="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{H-mB+32}" text-anchor="middle" font-size="18" font-family="Arial">{ds}</text>')
    save_svg(lines, svg_path, W, H)


def fig6_scatter(rel_dfs, png_path, svg_path):
    labels = list(rel_dfs.keys())
    panels = len(labels)
    W, H = 420 * panels, 460
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ft, fk, fl = get_font(26, True), get_font(14), get_font(13)
    d.text((20, 16), "Relationship between BM25 and Llama inclusion scores", fill="black", font=ft)
    svg = [
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="40" font-size="26" font-family="Arial" font-weight="700">Relationship between BM25 and Llama inclusion scores</text>',
    ]
    colors = {0: "#C44E52", 1: "#55A868"}
    for i, ds in enumerate(labels):
        df = rel_dfs[ds]
        left, top = 20 + i * 420, 70
        pw, ph = 340, 320
        x = df["bm25_score"].astype(float)
        y = df["llama_score"].astype(float)
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        if xmin == xmax:
            xmax = xmin + 1
        if ymin == ymax:
            ymax = ymin + 1

        def xmap(v):
            return left + 50 + (v - xmin) / (xmax - xmin) * (pw - 80)

        def ymap(v):
            return top + (ymax - v) / (ymax - ymin) * (ph - 60)

        d.rectangle([(left, top), (left + pw, top + ph)], outline="black", width=1)
        d.text((left + 10, top - 18), ds, fill="black", font=fl)
        svg.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="black" stroke-width="1"/>')
        svg.append(f'<text x="{left+10}" y="{top-4}" font-size="13" font-family="Arial">{ds}</text>')
        for _, r in df.iterrows():
            cx = xmap(float(r["bm25_score"]))
            cy = ymap(float(r["llama_score"]))
            col = colors[int(r["true_label"])]
            d.ellipse([(cx - 3, cy - 3), (cx + 3, cy + 3)], fill=col, outline=col)
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{col}" />')
        d.text((left + 90, top + ph + 8), "BM25 score", fill="black", font=fk)
        d.text((left + 4, top + ph / 2), "Llama score", fill="black", font=fk)
    img.save(png_path)
    save_svg(svg, svg_path, W, H)


def fig7_pca(coords, labels, title, png_path, svg_path):
    W, H = 760, 640
    mL, mR, mT, mB = 70, 40, 80, 60
    pw, ph = W - mL - mR, H - mT - mB
    x = coords[:, 0]
    y = coords[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymax = ymin + 1

    def xmap(v):
        return mL + (v - xmin) / (xmax - xmin) * pw

    def ymap(v):
        return mT + (ymax - v) / (ymax - ymin) * ph

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ft, fk = get_font(26, True), get_font(14)
    d.text((mL, 20), title, fill="black", font=ft)
    d.rectangle([(mL, mT), (W - mR, H - mB)], outline="black", width=1)
    colors = {0: "#C44E52", 1: "#55A868"}
    for i in range(len(coords)):
        cx = xmap(float(coords[i, 0]))
        cy = ymap(float(coords[i, 1]))
        col = colors[int(labels[i])]
        d.ellipse([(cx - 2, cy - 2), (cx + 2, cy + 2)], fill=col, outline=col)
    d.text((W / 2 - 30, H - 38), "PC1", fill="black", font=fk)
    d.text((18, H / 2), "PC2", fill="black", font=fk)
    img.save(png_path)

    lines = [
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{mL}" y="42" font-size="26" font-family="Arial" font-weight="700">{title}</text>',
        f'<rect x="{mL}" y="{mT}" width="{pw}" height="{ph}" fill="none" stroke="black" stroke-width="1"/>',
    ]
    colors = {0: "#C44E52", 1: "#55A868"}
    for i in range(len(coords)):
        cx = xmap(float(coords[i, 0]))
        cy = ymap(float(coords[i, 1]))
        col = colors[int(labels[i])]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2" fill="{col}" />')
    save_svg(lines, svg_path, W, H)


def main():
    main_xlsx = find_file(ROOT, "manuscript_main_tables_v2_with_bm25.xlsx")
    dataset_xlsx = find_file(ROOT, "dataset_characteristics_table_v2.xlsx")
    bm25_xlsx = find_file(ROOT, "bm25_baseline_results_v3.xlsx")
    out_xlsx = os.path.join(os.path.dirname(main_xlsx), "attribution_analysis_v2_precise_scores.xlsx")

    fig_dir = None
    for rr, _, _ in os.walk(ROOT):
        if os.path.basename(rr).lower() == "02_current_figures":
            fig_dir = rr
            break
    if not all([main_xlsx, dataset_xlsx, bm25_xlsx, fig_dir]):
        raise RuntimeError("Missing required input/output locations")

    prediction_map = {
        "Anmarkrud_2022": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Anmarkrud_2022\C001\outputs\Anmarkrud_2022_long4096_C001\llama_logreg_predictions.csv",
        "Chan_CD011218": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Chan_CD011218\C001\outputs\CD011218_long4096_C001\llama_logreg_predictions.csv",
        "Theobald_2021": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Theobald_2021\C001\outputs\Theobald_2021_long4096_C001\llama_logreg_predictions.csv",
    }
    hidden_map = {
        "Anmarkrud_2022": {
            "X": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Anmarkrud_2022\shared_features\Anmarkrud_2022_long4096\X_llama31_8b_short_criteria_last_token.npy",
            "y": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Anmarkrud_2022\shared_features\Anmarkrud_2022_long4096\y_labels.npy",
            "metadata": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Anmarkrud_2022\shared_features\Anmarkrud_2022_long4096\metadata.csv",
        },
        "Chan_CD011218": {
            "X": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Chan_CD011218\shared_features\CD011218_long4096\X_llama31_8b_review_data_last_token.npy",
            "y": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Chan_CD011218\shared_features\CD011218_long4096\y_labels.npy",
            "metadata": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Chan_CD011218\shared_features\CD011218_long4096\metadata.csv",
        },
        "Theobald_2021": {
            "X": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Theobald_2021\shared_features\Theobald_2021_long4096\X_llama31_8b_short_criteria_last_token.npy",
            "y": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Theobald_2021\shared_features\Theobald_2021_long4096\y_labels.npy",
            "metadata": r"SOURCE_RESULTS_ROOT_PLACEHOLDER\short_criteria_long4096\Theobald_2021\shared_features\Theobald_2021_long4096\metadata.csv",
        },
    }

    main_df = pd.read_excel(main_xlsx, sheet_name="main_high_recall_results")
    main_df["dataset"] = main_df["dataset"].map(normalize_dataset)
    dset_df = pd.read_excel(dataset_xlsx, sheet_name="dataset_characteristics")
    dset_df["dataset"] = dset_df["dataset"].map(normalize_dataset)
    bm25_pred = pd.read_excel(bm25_xlsx, sheet_name="bm25_prediction_scores")
    bm25_pred["dataset"] = bm25_pred["dataset"].map(normalize_dataset)

    pred_audit_rows = []
    hidden_audit_rows = []
    missing_rows = []
    source_rows = []
    exact_pred_dfs = {}

    for ds in EXPECTED:
        p = prediction_map.get(ds)
        if not p or not os.path.exists(p):
            pred_audit_rows.append(
                {
                    "dataset": ds,
                    "prediction_file": p,
                    "rows": np.nan,
                    "label_col": "",
                    "score_col": "",
                    "record_id_col": "",
                    "status": "missing",
                    "notes": "Exact short_criteria_long4096/C001 prediction file not found",
                }
            )
            missing_rows.append(
                {
                    "dataset": ds,
                    "missing_item": "prediction_file",
                    "reason": "Exact main-model prediction file missing",
                    "candidate_files_checked": p or "",
                    "notes": "",
                }
            )
            continue
        df = pd.read_csv(p)
        label_col = "y_true" if "y_true" in df.columns else ("label_int" if "label_int" in df.columns else "")
        score_col = "prob_include" if "prob_include" in df.columns else ""
        rid_col = "record_id" if "record_id" in df.columns else ""
        inferred = normalize_dataset(df["dataset"].iloc[0]) if "dataset" in df.columns else ds
        y = df[label_col].map(label_to_int) if label_col else pd.Series(dtype=float)
        ones = int((y == 1).sum()) if not y.empty else np.nan
        notes = []
        if len(df) == EXPECTED[ds]["n"]:
            notes.append("row_count_matches_expected_n")
        if pd.notna(ones) and ones == EXPECTED[ds]["include"]:
            notes.append("label_distribution_matches_expected_include")
        exact_pred_dfs[ds] = df.copy()
        pred_audit_rows.append(
            {
                "dataset": ds,
                "prediction_file": p,
                "rows": len(df),
                "label_col": label_col,
                "score_col": score_col,
                "record_id_col": rid_col,
                "status": "ok",
                "notes": f"dataset_inferred={inferred}; " + "; ".join(notes),
            }
        )
        source_rows.append({"file_role": f"prediction_{ds}", "path": p, "notes": "Exact short_criteria_long4096/C001 prediction file"})

    hidden_data = {}
    for ds in EXPECTED:
        hm = hidden_map.get(ds, {})
        xp, yp, mp = hm.get("X"), hm.get("y"), hm.get("metadata")
        status = "ok"
        notes = []
        observed_include = np.nan
        label_positive_value = ""
        x_shape = ""
        y_length = np.nan
        if not (xp and os.path.exists(xp)):
            status = "missing_X"
            missing_rows.append({"dataset": ds, "missing_item": "X_file", "reason": "X file missing", "candidate_files_checked": xp or "", "notes": ""})
        if not (yp and os.path.exists(yp)):
            status = "missing_y" if status == "ok" else status
            missing_rows.append({"dataset": ds, "missing_item": "y_file", "reason": "y file missing", "candidate_files_checked": yp or "", "notes": ""})
        x = y = meta = None
        if status == "ok":
            x = np.load(xp)
            y = np.load(yp)
            x_shape = str(tuple(x.shape))
            y_length = int(len(y))
            if x.ndim != 2:
                status = "bad_X_dim"
                notes.append("X is not 2D")
            if len(y) != x.shape[0]:
                status = "X_y_length_mismatch"
                notes.append("X rows != y length")
            n1 = int((y == 1).sum())
            n0 = int((y == 0).sum())
            if n1 == EXPECTED[ds]["include"]:
                observed_include = n1
                label_positive_value = "1"
            elif n0 == EXPECTED[ds]["include"]:
                observed_include = n0
                label_positive_value = "0"
                y = 1 - y
                notes.append("y flipped so INCLUDE=1")
            else:
                status = "label_polarity_ambiguous"
                observed_include = max(n1, n0)
                notes.append(f"unexpected label counts: n1={n1}, n0={n0}")
            if mp and os.path.exists(mp):
                meta = pd.read_csv(mp)
            hidden_data[ds] = {"X": x, "y": y.astype(int) if status == "ok" else y, "metadata": meta, "X_file": xp, "y_file": yp, "metadata_file": mp}
            source_rows.append({"file_role": f"hidden_state_{ds}", "path": xp, "notes": "Exact short_criteria_long4096 shared_features X file"})
            source_rows.append({"file_role": f"hidden_labels_{ds}", "path": yp, "notes": "Exact short_criteria_long4096 shared_features y file"})
            if mp and os.path.exists(mp):
                source_rows.append({"file_role": f"metadata_{ds}", "path": mp, "notes": "Shared_features metadata"})
        hidden_audit_rows.append(
            {
                "dataset": ds,
                "X_file": xp or "",
                "y_file": yp or "",
                "metadata_file": mp or "",
                "X_shape": x_shape,
                "y_length": y_length,
                "expected_n": EXPECTED[ds]["n"],
                "expected_include": EXPECTED[ds]["include"],
                "observed_include": observed_include,
                "label_positive_value": label_positive_value,
                "status": status,
                "notes": "; ".join(notes),
            }
        )

    # Task C1 ceiling
    ceiling_rows = []
    for ds in EXPECTED:
        a = dset_df[dset_df["dataset"] == ds].iloc[0]
        m = main_df[main_df["dataset"] == ds].iloc[0]
        n_samples = int(a["n_samples"])
        n_inc = int(a["n_include"])
        n_exc = int(a["n_exclude"])
        prev = float(a["include_prevalence"])
        allowed95 = math.floor(0.05 * n_inc)
        max_wsr95 = (n_exc + allowed95) / n_samples
        max_wss95 = max_wsr95 - 0.05
        obs95 = float(m["WSS95"])
        ratio95 = obs95 / max_wss95 if max_wss95 != 0 else np.nan
        notes = []
        if prev > 0.40:
            notes.append("high inclusion prevalence limits maximum work savings")
        if pd.notna(ratio95) and ratio95 > 0.75:
            notes.append("probe captures most available WSS@95 ceiling")
        if pd.notna(ratio95) and ratio95 < 0.50:
            notes.append("large remaining gap to theoretical ceiling")
        ceiling_rows.append(
            {
                "dataset": ds,
                "theoretical_max_WSS95": max_wss95,
                "observed_WSS95": obs95,
                "observed_to_max_ratio": ratio95,
                "interpretation_note": "; ".join(notes),
            }
        )
    ceiling_df = pd.DataFrame(ceiling_rows)

    # exact Llama score separation + relation + error examples
    llama_sep_rows = []
    relationship_rows = []
    error_rows = []
    fig5_dfs = {}
    fig6_dfs = {}
    for ds in EXPECTED:
        if ds not in exact_pred_dfs:
            llama_sep_rows.append({"dataset": ds, "n_samples": np.nan, "n_include": np.nan, "n_exclude": np.nan, "include_score_median": np.nan, "exclude_score_median": np.nan, "include_score_mean": np.nan, "exclude_score_mean": np.nan, "notes": "prediction_file_missing"})
            relationship_rows.append({"dataset": ds, "n_aligned_records": np.nan, "alignment_key": "", "spearman_r": np.nan, "pearson_r": np.nan, "notes": "prediction_file_missing"})
            continue
        df = exact_pred_dfs[ds].copy()
        score_col = "prob_include"
        label_col = "y_true" if "y_true" in df.columns else "label_int"
        rid_col = "record_id" if "record_id" in df.columns else None
        use = pd.DataFrame({"dataset": ds, "record_id": df[rid_col], "true_label": df[label_col].map(label_to_int), "score": pd.to_numeric(df[score_col], errors="coerce")})
        title_col = "title" if "title" in df.columns else None
        abstract_col = "abstract" if "abstract" in df.columns else None
        if title_col:
            use["title"] = df[title_col]
        if abstract_col:
            use["abstract"] = df[abstract_col]
        # merge bm25 title/abstract where available
        bm = bm25_pred[bm25_pred["dataset"] == ds].copy()
        if not bm.empty and "record_id" in bm.columns:
            bm["true_label"] = bm["true_label"].map(label_to_int)
            use = use.merge(
                bm[["record_id", "title", "abstract", "bm25_score", "true_label"]].rename(columns={"true_label": "bm25_true_label"}),
                on="record_id",
                how="left",
                suffixes=("", "_bm25"),
            )
            if "title_bm25" in use.columns:
                use["title"] = use.get("title").fillna(use["title_bm25"]) if "title" in use.columns else use["title_bm25"]
                use = use.drop(columns=["title_bm25"])
            if "abstract_bm25" in use.columns:
                use["abstract"] = use.get("abstract").fillna(use["abstract_bm25"]) if "abstract" in use.columns else use["abstract_bm25"]
                use = use.drop(columns=["abstract_bm25"])
        use = use.dropna(subset=["true_label", "score"]).copy()
        use["true_label"] = use["true_label"].astype(int)
        fig5_dfs[ds] = use[["true_label", "score"]].copy()
        sep = score_sep_stats(use, "score")
        llama_sep_rows.append(
            {
                "dataset": ds,
                "n_samples": sep["n_samples"],
                "n_include": sep["n_include"],
                "n_exclude": sep["n_exclude"],
                "include_score_median": sep["include_score_median"],
                "exclude_score_median": sep["exclude_score_median"],
                "include_score_mean": sep["include_score_mean"],
                "exclude_score_mean": sep["exclude_score_mean"],
                "notes": "exact short_criteria_long4096 C001 prediction file",
            }
        )

        # relationship to BM25
        if "bm25_score" in use.columns and use["bm25_score"].notna().any():
            aligned = use.dropna(subset=["bm25_score"]).copy()
            aligned["bm25_score"] = pd.to_numeric(aligned["bm25_score"], errors="coerce")
            aligned = aligned.dropna(subset=["bm25_score"])
            fig6_dfs[ds] = aligned[["record_id", "true_label", "score", "bm25_score"]].rename(columns={"score": "llama_score"})
            relationship_rows.append(
                {
                    "dataset": ds,
                    "n_aligned_records": len(aligned),
                    "alignment_key": "record_id",
                    "spearman_r": spearman(aligned["score"], aligned["bm25_score"]),
                    "pearson_r": pearson(aligned["score"], aligned["bm25_score"]),
                    "notes": "exact short_criteria_long4096 C001 prediction aligned to BM25 by record_id",
                }
            )
        else:
            relationship_rows.append(
                {
                    "dataset": ds,
                    "n_aligned_records": 0,
                    "alignment_key": "",
                    "spearman_r": np.nan,
                    "pearson_r": np.nan,
                    "notes": "BM25 alignment unavailable",
                }
            )

        # R95 examples
        th = float(main_df[main_df["dataset"] == ds]["WSS95_threshold"].iloc[0])
        use["predicted_label"] = (use["score"] >= th).astype(int)
        use["distance_to_threshold"] = (use["score"] - th).abs()
        use["error_type"] = np.where(
            (use["true_label"] == 1) & (use["predicted_label"] == 0),
            "FN",
            np.where((use["true_label"] == 0) & (use["predicted_label"] == 1), "FP", ""),
        )
        fn_rows = use[use["error_type"] == "FN"].sort_values("distance_to_threshold")
        fp_rows = use[use["error_type"] == "FP"].sort_values("distance_to_threshold").head(10)
        for _, r in pd.concat([fn_rows, fp_rows]).iterrows():
            error_rows.append(
                {
                    "dataset": ds,
                    "error_type": r["error_type"],
                    "record_id": r["record_id"],
                    "true_label": r["true_label"],
                    "predicted_score": r["score"],
                    "threshold": th,
                    "title": r.get("title", np.nan),
                    "abstract": r.get("abstract", np.nan),
                    "notes": "exact prediction file; sorted by distance to R95 threshold" if r["error_type"] == "FN" else "top 10 FP closest to R95 threshold",
                }
            )

    llama_sep_df = pd.DataFrame(llama_sep_rows)
    relationship_df = pd.DataFrame(relationship_rows)
    error_df = pd.DataFrame(error_rows)

    # hidden-state analysis
    centroid_rows = []
    nearest_rows = []
    pca_rows = []
    for ds in EXPECTED:
        if ds not in hidden_data:
            continue
        item = hidden_data[ds]
        x = item["X"].astype(np.float32)
        y = item["y"].astype(int)
        meta = item["metadata"]
        if x.ndim != 2 or len(y) != x.shape[0]:
            continue
        spaces = {}
        spaces["raw"] = x
        mu = x.mean(axis=0, keepdims=True)
        sd = x.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        spaces["standardized"] = (x - mu) / sd
        for space_name, Xs in spaces.items():
            inc = Xs[y == 1]
            exc = Xs[y == 0]
            if len(inc) == 0 or len(exc) == 0:
                continue
            c_inc = inc.mean(axis=0)
            c_exc = exc.mean(axis=0)
            centroid_distance = float(np.linalg.norm(c_inc - c_exc))
            cos_dist = cosine_distance(c_inc, c_exc)
            within_inc = row_dists(inc, c_inc)
            within_exc = row_dists(exc, c_exc)
            mean_within_inc = float(within_inc.mean())
            mean_within_exc = float(within_exc.mean())
            pooled = float((mean_within_inc + mean_within_exc) / 2.0)
            ratio = centroid_distance / pooled if pooled != 0 else np.nan
            note = (
                "relatively clearer class-level separation"
                if pd.notna(ratio) and ratio >= 0.50
                else "moderate class-level separation"
                if pd.notna(ratio) and ratio >= 0.25
                else "weak class-level separation"
            )
            centroid_rows.append(
                {
                    "dataset": ds,
                    "feature_space": space_name,
                    "n_samples": len(y),
                    "n_include": int((y == 1).sum()),
                    "n_exclude": int((y == 0).sum()),
                    "feature_dim": Xs.shape[1],
                    "centroid_distance_l2": centroid_distance,
                    "cosine_distance_between_centroids": cos_dist,
                    "mean_within_include_distance": mean_within_inc,
                    "mean_within_exclude_distance": mean_within_exc,
                    "pooled_within_distance": pooled,
                    "centroid_separation_ratio": ratio,
                    "interpretation_note": note,
                }
            )
            d_inc = row_dists(Xs, c_inc)
            d_exc = row_dists(Xs, c_exc)
            score = d_exc - d_inc
            metric = threshold_metrics(pd.DataFrame({"true_label": y, "score": score}), "score", "true_label", 0.0)
            nearest_rows.append(
                {
                    "dataset": ds,
                    "feature_space": space_name,
                    "AUROC": auroc_manual(y, score),
                    "AP": ap_manual(y, score),
                    "accuracy": metric["accuracy"],
                    "recall": metric["recall"],
                    "specificity": metric["specificity"],
                    "TN": metric["tn"],
                    "FP": metric["fp"],
                    "FN": metric["fn"],
                    "TP": metric["tp"],
                    "notes": "nearest-centroid diagnostic using score = distance_to_exclude - distance_to_include",
                }
            )

        # PCA on standardized only
        Xs = spaces["standardized"]
        idx_inc = np.where(y == 1)[0]
        idx_exc = np.where(y == 0)[0]
        keep = idx_inc.tolist()
        remaining = max(0, 2000 - len(keep))
        if len(idx_exc) > remaining:
            rng = np.random.default_rng(42)
            sample_exc = rng.choice(idx_exc, size=remaining, replace=False)
            keep.extend(sample_exc.tolist())
        else:
            keep.extend(idx_exc.tolist())
        keep = np.array(sorted(keep))
        X_plot = Xs[keep]
        y_plot = y[keep]
        coords, evr = pca_2d(X_plot)
        suffix = {"Anmarkrud_2022": "7a", "Chan_CD011218": "7b", "Theobald_2021": "7c"}[ds]
        png = os.path.join(fig_dir, f"figure{suffix}_hidden_state_pca_{ds}_v1.png")
        svg = os.path.join(fig_dir, f"figure{suffix}_hidden_state_pca_{ds}_v1.svg")
        fig7_pca(coords, y_plot, f"Hidden-state PCA: {ds}", png, svg)
        pca_rows.append(
            {
                "dataset": ds,
                "n_points_plotted": len(keep),
                "explained_variance_PC1": float(evr[0]) if len(evr) > 0 else np.nan,
                "explained_variance_PC2": float(evr[1]) if len(evr) > 1 else np.nan,
                "explained_variance_total_PC1_PC2": float(evr.sum()) if len(evr) else np.nan,
                "figure_png": png,
                "figure_svg": svg,
                "notes": "standardized hidden-state PCA; INCLUDE retained fully, EXCLUDE downsampled if needed",
            }
        )

    centroid_df = pd.DataFrame(centroid_rows)
    nearest_df = pd.DataFrame(nearest_rows)
    pca_df = pd.DataFrame(pca_rows)

    # Figures 4/5/6
    fig4_png = os.path.join(fig_dir, "figure4_wss_ceiling_vs_observed_v2.png")
    fig4_svg = os.path.join(fig_dir, "figure4_wss_ceiling_vs_observed_v2.svg")
    fig4_bar(ceiling_df, fig4_png, fig4_svg)
    fig5_png = os.path.join(fig_dir, "figure5_score_separation_by_label_v2.png")
    fig5_svg = os.path.join(fig_dir, "figure5_score_separation_by_label_v2.svg")
    fig5_boxplot(fig5_dfs, fig5_png, fig5_svg)
    fig6_png = os.path.join(fig_dir, "figure6_llama_vs_bm25_score_relationship_v2.png")
    fig6_svg = os.path.join(fig_dir, "figure6_llama_vs_bm25_score_relationship_v2.svg")
    fig6_done = False
    if fig6_dfs:
        fig6_scatter(fig6_dfs, fig6_png, fig6_svg)
        fig6_done = True

    source_rows.extend(
        [
            {"file_role": "main_results", "path": main_xlsx, "notes": "Used main_high_recall_results sheet"},
            {"file_role": "dataset_characteristics", "path": dataset_xlsx, "notes": "Used dataset_characteristics sheet"},
            {"file_role": "bm25_results", "path": bm25_xlsx, "notes": "Used bm25_prediction_scores and summaries"},
            {"file_role": "figure4_output", "path": fig4_png, "notes": "Generated from exact ceiling analysis"},
            {"file_role": "figure5_output", "path": fig5_png, "notes": "Generated from exact prediction-level Llama scores"},
            {"file_role": "figure6_output", "path": fig6_png if fig6_done else "", "notes": "Generated from exact Llama/BM25 score alignment by record_id" if fig6_done else "Not generated"},
        ]
    )
    source_df = pd.DataFrame(source_rows).drop_duplicates()
    pred_audit_df = pd.DataFrame(pred_audit_rows)
    hidden_audit_df = pd.DataFrame(hidden_audit_rows)
    missing_df = pd.DataFrame(missing_rows, columns=["dataset", "missing_item", "reason", "candidate_files_checked", "notes"])

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        pred_audit_df.to_excel(w, sheet_name="prediction_file_audit", index=False)
        hidden_audit_df.to_excel(w, sheet_name="hidden_state_file_audit", index=False)
        ceiling_df.to_excel(w, sheet_name="wss_ceiling_analysis", index=False)
        llama_sep_df.to_excel(w, sheet_name="llama_score_separation_summary", index=False)
        relationship_df.to_excel(w, sheet_name="bm25_llama_relationship_summary", index=False)
        error_df.to_excel(w, sheet_name="R95_error_examples", index=False)
        centroid_df.to_excel(w, sheet_name="centroid_separability", index=False)
        nearest_df.to_excel(w, sheet_name="nearest_centroid_diagnostic", index=False)
        pca_df.to_excel(w, sheet_name="pca_summary", index=False)
        missing_df.to_excel(w, sheet_name="missing_inputs", index=False)
        source_df.to_excel(w, sheet_name="source_files_used", index=False)

    wb = load_workbook(out_xlsx)
    for ws in wb.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "A2"
        headers = {ws.cell(1, c).value: c for c in range(1, ws.max_column + 1)}
        dec_cols = {
            "theoretical_max_WSS95",
            "observed_WSS95",
            "observed_to_max_ratio",
            "include_score_median",
            "exclude_score_median",
            "include_score_mean",
            "exclude_score_mean",
            "spearman_r",
            "pearson_r",
            "predicted_score",
            "threshold",
            "centroid_distance_l2",
            "cosine_distance_between_centroids",
            "mean_within_include_distance",
            "mean_within_exclude_distance",
            "pooled_within_distance",
            "centroid_separation_ratio",
            "AUROC",
            "AP",
            "accuracy",
            "recall",
            "specificity",
            "explained_variance_PC1",
            "explained_variance_PC2",
            "explained_variance_total_PC1_PC2",
        }
        int_cols = {
            "rows",
            "y_length",
            "expected_n",
            "expected_include",
            "observed_include",
            "n_samples",
            "n_include",
            "n_exclude",
            "n_aligned_records",
            "record_id",
            "true_label",
            "TN",
            "FP",
            "FN",
            "TP",
            "feature_dim",
            "n_points_plotted",
        }
        for h, ci in headers.items():
            if h == "include_prevalence":
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, ci).number_format = "0.0%"
            if h in dec_cols:
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, ci).number_format = "0.000"
            if h in int_cols:
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, ci).number_format = "0"
        for target in ["observed_to_max_ratio", "theoretical_max_WSS95", "observed_WSS95", "spearman_r", "pearson_r", "centroid_separation_ratio"]:
            if target in headers and ws.max_row >= 2:
                col = ws.cell(1, headers[target]).column_letter
                ws.conditional_formatting.add(
                    f"{col}2:{col}{ws.max_row}",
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
    wb.save(out_xlsx)

    print("EXCEL=" + out_xlsx)
    print("FIG4=" + fig4_png)
    print("FIG5=" + fig5_png)
    print("FIG6=" + (fig6_png if fig6_done else "NOT_GENERATED"))
    print("FOUND_PREDICTIONS=" + str(sum(pred_audit_df["status"].eq("ok"))))
    for _, r in pred_audit_df.iterrows():
        print(f"PRED::{r['dataset']}::{r['prediction_file']}::{r['status']}")
    print("FIG5_EXACT_REBUILT=Yes")
    print("FIG6_EXACT_REBUILT=" + ("Yes" if fig6_done else "No"))
    for _, r in ceiling_df.iterrows():
        print(f"CEILING::{r['dataset']}::ratio={r['observed_to_max_ratio']:.3f}")
    for _, r in relationship_df.iterrows():
        print(f"REL::{r['dataset']}::pearson={r.get('pearson_r', np.nan)}::spearman={r.get('spearman_r', np.nan)}")
    ok_hidden = hidden_audit_df["status"].eq("ok").sum()
    print("FOUND_HIDDEN_XY=" + str(int(ok_hidden)))
    std_cent = centroid_df[centroid_df["feature_space"] == "standardized"]
    for _, r in std_cent.iterrows():
        print(f"CENTROID::{r['dataset']}::ratio={r['centroid_separation_ratio']:.3f}")
    print("PCA_DONE=" + ("Yes" if not pca_df.empty else "No"))


if __name__ == "__main__":
    main()
