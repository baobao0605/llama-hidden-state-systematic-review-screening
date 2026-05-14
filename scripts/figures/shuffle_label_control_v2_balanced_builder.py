"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.formatting.rule import ColorScaleRule
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from PIL import Image, ImageDraw, ImageFont


TMP = Path(r"C:\Temp\shuffle_balanced_v2")
OUT_XLSX = TMP / "shuffle_label_control_v2_balanced.xlsx"
OUT_FIG8_PNG = TMP / "figure8_shuffle_control_wss95_v2_balanced.png"
OUT_FIG8_SVG = TMP / "figure8_shuffle_control_wss95_v2_balanced.svg"
OUT_FIG9_PNG = TMP / "figure9_shuffle_control_auroc_v2_balanced.png"
OUT_FIG9_SVG = TMP / "figure9_shuffle_control_auroc_v2_balanced.svg"

EXPECTED = {
    "Anmarkrud_2022": {"n": 2502, "include": 212},
    "Chan_CD011218": {"n": 690, "include": 14},
    "Theobald_2021": {"n": 518, "include": 240},
}

GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
B = 100
N_SPLITS = 5
RANDOM_STATE = 42


def infer_positive(y, expected_include):
    ones = int(np.sum(y == 1))
    zeros = int(np.sum(y == 0))
    if ones == expected_include:
        return 1
    if zeros == expected_include:
        return 0
    return None


def oof_scores(X, y, random_state=42):
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)
    scores = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.01,
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipe.fit(X[tr], y[tr])
        scores[te] = pipe.predict_proba(X[te])[:, 1]
    return scores


def threshold_sweep(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n = len(y)
    pos = int(y.sum())
    neg = int(n - pos)
    rows = []
    for thr in GRID:
        pred = (scores >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        recall = tp / pos if pos else np.nan
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        specificity = tn / neg if neg else np.nan
        work_saved_rate = (tn + fn) / n if n else np.nan
        rows.append(
            {
                "threshold": float(thr),
                "recall": float(recall) if recall == recall else np.nan,
                "precision": float(precision) if precision == precision else np.nan,
                "specificity": float(specificity) if specificity == specificity else np.nan,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "work_saved_rate": float(work_saved_rate) if work_saved_rate == work_saved_rate else np.nan,
                "WSS95": float(work_saved_rate - 0.05) if recall == recall and recall >= 0.95 else np.nan,
                "WSS99": float(work_saved_rate - 0.01) if recall == recall and recall >= 0.99 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def best_row(df, target):
    sub = df[df["recall"] >= target].copy()
    if sub.empty:
        return None
    sub.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, False], inplace=True)
    return sub.iloc[0]


def metric_summary(y, scores):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        auroc = np.nan
        ap = np.nan
    else:
        auroc = float(roc_auc_score(y, scores))
        ap = float(average_precision_score(y, scores))
    sweep = threshold_sweep(y, scores)
    r95 = best_row(sweep, 0.95)
    r99 = best_row(sweep, 0.99)
    return {
        "AUROC": auroc,
        "AP": ap,
        "WSS95": float(r95["WSS95"]) if r95 is not None and pd.notna(r95["WSS95"]) else np.nan,
        "WSS99": float(r99["WSS99"]) if r99 is not None and pd.notna(r99["WSS99"]) else np.nan,
    }


def ci_stats(values):
    s = pd.Series(values).dropna()
    if s.empty:
        return np.nan, np.nan, np.nan
    return float(s.mean()), float(s.std(ddof=1)), float((1 + np.sum(s >= 0)) / (len(s) + 1))


def draw_hist_panels(df, metric_col, observed_map, title, out_png, out_svg):
    datasets = list(EXPECTED.keys())
    width, height = 1400, 440
    panel_w = width // 3
    margin_top = 45
    font = ImageFont.load_default()
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((width // 2 - 170, 12), title, fill="black", font=font)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="22" text-anchor="middle" font-size="18">{title}</text>',
        '<text x="700" y="38" text-anchor="middle" font-size="11">class_weight=&quot;balanced&quot;; C=0.01; 5-fold OOF; B=100 permutations</text>',
    ]
    for i, ds in enumerate(datasets):
        sub = df[df["dataset"] == ds][metric_col].dropna().astype(float).to_numpy()
        obs = observed_map[ds]
        vals = np.concatenate([sub, np.array([obs])]) if len(sub) else np.array([obs])
        vmin, vmax = float(vals.min()), float(vals.max())
        pad = (vmax - vmin) * 0.08 if vmax > vmin else 0.05
        xr = (vmin - pad, vmax + pad)
        counts, edges = np.histogram(sub, bins=15, range=xr)
        max_count = max(int(counts.max()) if len(counts) else 0, 1)
        left = i * panel_w + 60
        top = margin_top + 30
        right = (i + 1) * panel_w - 30
        bottom = height - 70
        draw.rectangle((left, top, right, bottom), outline="black", width=1)
        draw.text((left + 90, margin_top + 8), ds, fill="black", font=font)
        svg.append(f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="none" stroke="black"/>')
        svg.append(f'<text x="{(left+right)/2}" y="{margin_top+18}" text-anchor="middle" font-size="12">{ds}</text>')
        for j, c in enumerate(counts):
            x0 = left + (j / len(counts)) * (right - left)
            x1 = left + ((j + 1) / len(counts)) * (right - left) - 1
            y1 = bottom
            y0 = bottom - (c / max_count) * (bottom - top)
            draw.rectangle((x0, y0, x1, y1), fill="#9AA6B2", outline="white")
            svg.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{max(x1-x0,1):.1f}" height="{max(y1-y0,1):.1f}" fill="#9AA6B2" stroke="white"/>')
        obs_x = left + ((obs - xr[0]) / (xr[1] - xr[0])) * (right - left)
        draw.line((obs_x, top, obs_x, bottom), fill="#C0392B", width=3)
        draw.text((obs_x - 12, top - 18), f"{obs:.3f}", fill="#C0392B", font=font)
        svg.append(f'<line x1="{obs_x:.1f}" y1="{top}" x2="{obs_x:.1f}" y2="{bottom}" stroke="#C0392B" stroke-width="3"/>')
        svg.append(f'<text x="{obs_x:.1f}" y="{top-6}" text-anchor="middle" font-size="11" fill="#C0392B">{obs:.3f}</text>')
        draw.text((left, bottom + 10), f"{xr[0]:.2f}", fill="black", font=font)
        draw.text((right - 25, bottom + 10), f"{xr[1]:.2f}", fill="black", font=font)
        svg.append(f'<text x="{left}" y="{bottom+22}" font-size="11">{xr[0]:.2f}</text>')
        svg.append(f'<text x="{right}" y="{bottom+22}" text-anchor="end" font-size="11">{xr[1]:.2f}</text>')
    svg.append("</svg>")
    img.save(out_png)
    out_svg.write_text("\n".join(svg), encoding="utf-8")


def apply_excel_formatting(path):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for c in ws[1]:
            c.font = Font(bold=True)
    if "shuffle_control_summary" in wb.sheetnames:
        ws = wb["shuffle_control_summary"]
        headers = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            for cell, header in zip(row, headers):
                if header is None:
                    continue
                h = str(header)
                if any(x in h for x in ["observed_", "null_mean_", "null_sd_", "empirical_p_", "C"]):
                    cell.number_format = "0.000"
                if h in {"n_samples", "n_include", "n_exclude", "B_permutations", "n_splits"}:
                    cell.number_format = "0"
        if "observed_WSS95" in headers:
            cidx = headers.index("observed_WSS95") + 1
            rng = f"{ws.cell(2, cidx).coordinate}:{ws.cell(ws.max_row, cidx).coordinate}"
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


def main():
    src_df = pd.read_excel(TMP / "attribution_analysis_v2_precise_scores.xlsx", sheet_name="hidden_state_file_audit")
    prev_df = pd.read_excel(TMP / "shuffle_label_control_v1.xlsx", sheet_name="shuffle_control_summary")

    summary_rows = []
    perm_rows = []
    obs_rows = []
    source_rows = []
    comparison_rows = []
    missing_rows = []

    for dataset, meta in EXPECTED.items():
        sub = src_df[src_df["dataset"] == dataset]
        if sub.empty:
            missing_rows.append({"dataset": dataset, "missing_item": "hidden_state_file_audit row", "reason": "dataset not found", "notes": ""})
            continue
        row = sub.iloc[0]
        x_file = str(row["X_file"])
        y_file = str(row["y_file"])
        try:
            X = np.load(x_file)
            y_raw = np.load(y_file)
        except Exception as exc:
            missing_rows.append({"dataset": dataset, "missing_item": "X/y load", "reason": str(exc), "notes": ""})
            continue
        pos_value = infer_positive(y_raw, meta["include"])
        if pos_value is None:
            missing_rows.append({"dataset": dataset, "missing_item": "label polarity", "reason": "Could not infer positive label value", "notes": ""})
            continue
        y = (y_raw == pos_value).astype(int)
        source_rows.append(
            {
                "dataset": dataset,
                "X_file": x_file,
                "y_file": y_file,
                "X_shape": str(tuple(X.shape)),
                "y_length": int(len(y)),
                "label_positive_value": int(pos_value),
                "status": "ok",
                "notes": "short_criteria_long4096 shared_features; class_weight='balanced'; threshold_grid=0.00:0.01:1.00",
            }
        )

        obs_scores = oof_scores(X, y, random_state=RANDOM_STATE)
        obs = metric_summary(y, obs_scores)
        obs_rows.append(
            {
                "dataset": dataset,
                "observed_AUROC": obs["AUROC"],
                "observed_AP": obs["AP"],
                "observed_WSS95": obs["WSS95"],
                "observed_WSS99": obs["WSS99"],
                "notes": "pipeline-matched rerun with class_weight='balanced', solver='liblinear', C=0.01, 5-fold OOF",
            }
        )

        rng = np.random.default_rng(RANDOM_STATE)
        ds_perm = []
        for b in range(1, B + 1):
            yp = rng.permutation(y)
            sp = oof_scores(X, yp, random_state=RANDOM_STATE)
            mets = metric_summary(yp, sp)
            rec = {
                "dataset": dataset,
                "permutation_id": b,
                "AUROC": mets["AUROC"],
                "AP": mets["AP"],
                "WSS95": mets["WSS95"],
                "WSS99": mets["WSS99"],
                "n_include_resampled": int(yp.sum()),
                "n_exclude_resampled": int(len(yp) - yp.sum()),
            }
            ds_perm.append(rec)
            perm_rows.append(rec)
        perm_df = pd.DataFrame(ds_perm)

        def null_stats(metric):
            s = perm_df[metric].dropna()
            return float(s.mean()), float(s.std(ddof=1)), float((1 + (s >= obs[metric]).sum()) / (len(s) + 1))

        au_mean, au_sd, au_p = null_stats("AUROC")
        ap_mean, ap_sd, ap_p = null_stats("AP")
        w95_mean, w95_sd, w95_p = null_stats("WSS95")
        w99_mean, w99_sd, w99_p = null_stats("WSS99")
        interp = ""
        if pd.notna(obs["WSS95"]) and obs["WSS95"] > w95_mean and w95_p <= 0.05:
            interp = "observed performance exceeds pipeline-matched shuffled-label control"
        summary_rows.append(
            {
                "dataset": dataset,
                "source": "rerun_balanced",
                "n_samples": int(len(y)),
                "n_include": int(y.sum()),
                "n_exclude": int(len(y) - y.sum()),
                "B_permutations": B,
                "observed_AUROC": obs["AUROC"],
                "null_mean_AUROC": au_mean,
                "null_sd_AUROC": au_sd,
                "empirical_p_AUROC": au_p,
                "observed_AP": obs["AP"],
                "null_mean_AP": ap_mean,
                "null_sd_AP": ap_sd,
                "empirical_p_AP": ap_p,
                "observed_WSS95": obs["WSS95"],
                "null_mean_WSS95": w95_mean,
                "null_sd_WSS95": w95_sd,
                "empirical_p_WSS95": w95_p,
                "observed_WSS99": obs["WSS99"],
                "null_mean_WSS99": w99_mean,
                "null_sd_WSS99": w99_sd,
                "empirical_p_WSS99": w99_p,
                "class_weight": "balanced",
                "solver": "liblinear",
                "C": 0.01,
                "n_splits": N_SPLITS,
                "threshold_grid": "0.00:0.01:1.00",
                "interpretation_note": interp,
            }
        )

        old = prev_df[prev_df["dataset"] == dataset].iloc[0]
        comparison_rows.append(
            {
                "dataset": dataset,
                "old_observed_WSS95": float(old["observed_WSS95"]),
                "new_observed_WSS95": obs["WSS95"],
                "old_null_mean_WSS95": float(old["null_mean_WSS95"]),
                "new_null_mean_WSS95": w95_mean,
                "old_class_weight": "None (v1 rerun control)",
                "new_class_weight": "balanced",
                "notes": "v2 rerun matches main logistic-regression class_weight setting",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    perm_df = pd.DataFrame(perm_rows)
    obs_df = pd.DataFrame(obs_rows)
    source_df = pd.DataFrame(source_rows)
    comp_df = pd.DataFrame(comparison_rows)
    missing_df = pd.DataFrame(missing_rows)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="shuffle_control_summary", index=False)
        perm_df.to_excel(writer, sheet_name="permutation_distribution", index=False)
        obs_df.to_excel(writer, sheet_name="observed_scores_summary", index=False)
        source_df.to_excel(writer, sheet_name="source_files_used", index=False)
        comp_df.to_excel(writer, sheet_name="previous_shuffle_v1_comparison", index=False)
        missing_df.to_excel(writer, sheet_name="missing_inputs", index=False)
    apply_excel_formatting(OUT_XLSX)

    observed_w95 = {r["dataset"]: r["observed_WSS95"] for r in summary_rows}
    observed_au = {r["dataset"]: r["observed_AUROC"] for r in summary_rows}
    draw_hist_panels(perm_df, "WSS95", observed_w95, "Pipeline-matched shuffle-label control for WSS@95", OUT_FIG8_PNG, OUT_FIG8_SVG)
    draw_hist_panels(perm_df, "AUROC", observed_au, "Pipeline-matched shuffle-label control for AUROC", OUT_FIG9_PNG, OUT_FIG9_SVG)

    print(f"XLSX={OUT_XLSX}")
    print(f"FIG8={OUT_FIG8_PNG}")
    print(f"FIG9={OUT_FIG9_PNG}")
    for _, r in summary_df.iterrows():
        print(
            f"ROW::{r['dataset']}::WSS95={r['observed_WSS95']:.6f}|NULL_WSS95={r['null_mean_WSS95']:.6f}|P_WSS95={r['empirical_p_WSS95']:.6f}|AUROC={r['observed_AUROC']:.6f}|NULL_AUROC={r['null_mean_AUROC']:.6f}|P_AUROC={r['empirical_p_AUROC']:.6f}"
        )


if __name__ == "__main__":
    main()
