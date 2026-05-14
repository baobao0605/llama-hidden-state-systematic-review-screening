"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

#!/usr/bin/env python3
"""
Reproduce threshold-sweep tables from out-of-fold prediction probabilities.

Expected input CSV columns:
- y_true: binary labels, 1 = include, 0 = exclude
- y_prob or prob_include: model probability/score for include
Optional columns: dataset, config_label, fold, record_id

Example:
python reproduce_threshold_sweep.py --pred_csv oof_predictions.csv --out_csv threshold_sweep.csv
"""
import argparse
import numpy as np
import pandas as pd


def choose_score_column(df):
    for col in ["y_prob", "prob_include", "score", "probability", "p_include"]:
        if col in df.columns:
            return col
    raise ValueError("No score column found. Expected one of: y_prob, prob_include, score, probability, p_include")


def threshold_sweep(y_true, score):
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score).astype(float)
    thresholds = sorted(np.unique(score), reverse=True)
    rows = []
    for t in thresholds:
        pred = (score >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        specificity = tn / (tn + fp) if (tn + fp) else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else np.nan
        wss95 = ((tn + fn) / len(y_true)) - 0.05
        rows.append({
            "threshold": float(t), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "recall": recall, "precision": precision, "specificity": specificity,
            "f1": f1, "n_pred_include": int(pred.sum()),
            "n_pred_exclude": int((pred == 0).sum()), "wss95": wss95,
        })
    return pd.DataFrame(rows)


def best_operating_points(sweep):
    out = {}
    out["best_f1"] = sweep.loc[sweep["f1"].idxmax()].to_dict()
    fn0 = sweep[sweep["fn"] == 0]
    if len(fn0):
        out["fn0_max_specificity"] = fn0.sort_values(["specificity", "threshold"], ascending=[False, False]).iloc[0].to_dict()
    for target in [0.95, 0.99]:
        cand = sweep[sweep["recall"] >= target]
        if len(cand):
            key = f"recall_at_least_{target}"
            out[key] = cand.sort_values(["specificity", "threshold"], ascending=[False, False]).iloc[0].to_dict()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--summary_csv", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.pred_csv)
    score_col = choose_score_column(df)
    if "y_true" not in df.columns:
        raise ValueError("Input must contain y_true column")
    sweep = threshold_sweep(df["y_true"], df[score_col])
    sweep.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved threshold sweep: {args.out_csv}")

    summary = pd.DataFrame(best_operating_points(sweep)).T.reset_index().rename(columns={"index":"operating_point"})
    if args.summary_csv:
        summary.to_csv(args.summary_csv, index=False, encoding="utf-8-sig")
        print(f"Saved summary: {args.summary_csv}")
    else:
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
