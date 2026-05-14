"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import argparse
import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_threshold(y_true, prob_include, threshold):
    y_pred = (prob_include >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_pred_include": int(y_pred.sum()),
        "n_pred_exclude": int((y_pred == 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Predictions CSV containing y_true and prob_include.")
    parser.add_argument("--out_csv", required=True, help="Output threshold sweep CSV.")
    parser.add_argument("--out_json", required=True, help="Output summary JSON.")
    parser.add_argument("--step", type=float, default=0.01, help="Threshold step size.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    df = pd.read_csv(args.pred)

    required_cols = {"y_true", "prob_include"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Predictions CSV is missing columns: {missing}. Columns: {df.columns.tolist()}")

    y_true = df["y_true"].astype(int).to_numpy()
    prob_include = df["prob_include"].astype(float).to_numpy()

    thresholds = np.arange(0.0, 1.0 + args.step, args.step)
    rows = [evaluate_threshold(y_true, prob_include, t) for t in thresholds]

    sweep = pd.DataFrame(rows)

    # 1. 默认 0.5 threshold 的结果
    default_row = sweep.iloc[(sweep["threshold"] - 0.5).abs().argsort()[:1]].iloc[0].to_dict()

    # 2. F1 最高的 threshold
    best_f1_row = sweep.sort_values(
        ["f1", "recall", "precision"],
        ascending=[False, False, False]
    ).iloc[0].to_dict()

    # 3. 在 FN = 0 的前提下，找 FP 最少的 threshold
    zero_fn = sweep[sweep["fn"] == 0].copy()

    if len(zero_fn) > 0:
        best_zero_fn_row = zero_fn.sort_values(
            ["fp", "threshold"],
            ascending=[True, False]
        ).iloc[0].to_dict()
    else:
        best_zero_fn_row = None

    # 4. 在 recall >= 0.99 的前提下，找 FP 最少的 threshold
    high_recall = sweep[sweep["recall"] >= 0.99].copy()

    if len(high_recall) > 0:
        best_high_recall_row = high_recall.sort_values(
            ["fp", "threshold"],
            ascending=[True, False]
        ).iloc[0].to_dict()
    else:
        best_high_recall_row = None

    summary = {
        "input_predictions": args.pred,
        "n_samples": int(len(df)),
        "threshold_step": args.step,
        "default_threshold_0_5": default_row,
        "best_f1_threshold": best_f1_row,
        "best_threshold_with_fn_0": best_zero_fn_row,
        "best_threshold_with_recall_at_least_0_99": best_high_recall_row,
        "interpretation_note": (
            "Threshold tuning does not retrain the model. It only changes the rule "
            "prob_include >= threshold -> INCLUDE. For systematic review screening, "
            "a useful operating point is often the highest threshold that yields FN = 0, "
            "or the smallest FP among thresholds with FN = 0."
        ),
    }

    sweep.to_csv(args.out_csv, index=False, encoding="utf-8-sig")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Saved threshold sweep to:", args.out_csv)
    print("Saved summary to:", args.out_json)

    print("\nDefault threshold = 0.5:")
    print(json.dumps(default_row, indent=2, ensure_ascii=False))

    print("\nBest F1 threshold:")
    print(json.dumps(best_f1_row, indent=2, ensure_ascii=False))

    print("\nBest threshold with FN = 0:")
    print(json.dumps(best_zero_fn_row, indent=2, ensure_ascii=False))

    print("\nBest threshold with recall >= 0.99:")
    print(json.dumps(best_high_recall_row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()