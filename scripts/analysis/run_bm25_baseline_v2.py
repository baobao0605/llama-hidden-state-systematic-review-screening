"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def simple_tokenize(text: str) -> List[str]:
    if text is None:
        return []
    return re.findall(r"\b\w+\b", str(text).lower())


class BM25Custom:
    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.N = len(corpus_tokens)
        self.doc_lens = np.array([len(toks) for toks in corpus_tokens], dtype=float)
        self.avgdl = float(np.mean(self.doc_lens)) if self.N > 0 else 0.0

        self.df = {}
        for toks in corpus_tokens:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1

        self.idf = {t: math.log(1.0 + (self.N - d + 0.5) / (d + 0.5)) for t, d in self.df.items()}

        self.tf_docs = []
        for toks in corpus_tokens:
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.tf_docs.append(tf)

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=float)
        if self.N == 0 or len(query_tokens) == 0:
            return scores

        uq = list(dict.fromkeys(query_tokens))
        for i, tf_doc in enumerate(self.tf_docs):
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 0.0))
            s = 0.0
            for t in uq:
                f = tf_doc.get(t, 0)
                if f <= 0:
                    continue
                s += self.idf.get(t, 0.0) * ((f * (self.k1 + 1.0)) / (f + denom_norm))
            scores[i] = s
        return scores


def bm25_scores(corpus_tokens: List[List[str]], query_tokens: List[str]) -> np.ndarray:
    try:
        from rank_bm25 import BM25Okapi  # type: ignore
        return np.array(BM25Okapi(corpus_tokens).get_scores(query_tokens), dtype=float)
    except Exception:
        return BM25Custom(corpus_tokens).get_scores(query_tokens)


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j

    sum_pos = float(np.sum(ranks[y_true == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_manual(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos

    ap = 0.0
    prev = 0.0
    for i in range(len(y)):
        if y[i] == 1:
            ap += precision[i] * (recall[i] - prev)
            prev = recall[i]
    return float(ap)


def normalize_from_original(v) -> Optional[int]:
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    pos = {"include", "included", "eligible", "relevant", "1", "true", "yes"}
    neg = {"exclude", "excluded", "ineligible", "irrelevant", "0", "false", "no"}
    if s in pos:
        return 1
    if s in neg:
        return 0
    return None


def clean_query(criteria_text: str) -> str:
    drop_exact = {"title:", "abstract:", "candidate title and abstract:"}
    out = []
    for line in criteria_text.splitlines():
        ln = line.strip()
        ln_low = ln.lower()
        if not ln:
            continue
        if any(tok in ln_low for tok in ["{title}", "{abstract}", "{title_abstract}"]):
            continue
        if ln_low in drop_exact:
            continue
        out.append(ln)
    return "\n".join(out)


def compute_metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (scores >= threshold).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    recall = safe_div(tp, tp + fn)
    precision = safe_div(tp, tp + fp)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0

    n = len(y_true)
    n_include = int(np.sum(y_true == 1))
    n_exclude = int(np.sum(y_true == 0))
    n_pred_include = int(np.sum(y_pred == 1))
    n_pred_exclude = int(np.sum(y_pred == 0))

    work_saved_rate = safe_div(n_pred_exclude, n)
    wss95 = (work_saved_rate - 0.05) if recall >= 0.95 else np.nan
    wss99 = (work_saved_rate - 0.01) if recall >= 0.99 else np.nan

    return {
        "threshold": float(threshold), "recall": float(recall), "precision": float(precision),
        "specificity": float(specificity), "f1": float(f1), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_samples": int(n), "n_include": n_include, "n_exclude": n_exclude,
        "n_pred_include": n_pred_include, "n_pred_exclude": n_pred_exclude,
        "work_saved_rate": float(work_saved_rate),
        "WSS95": float(wss95) if not pd.isna(wss95) else np.nan,
        "WSS99": float(wss99) if not pd.isna(wss99) else np.nan,
    }


def choose_best(rows: pd.DataFrame, criterion: str) -> pd.Series:
    if rows.empty:
        return pd.Series(dtype=object)
    if criterion == "best_f1":
        return rows.sort_values(["f1", "recall", "specificity", "threshold"], ascending=[False, False, False, True]).iloc[0]
    if criterion == "FN0":
        c = rows[rows["fn"] == 0]
        return c.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, True]).iloc[0] if not c.empty else pd.Series(dtype=object)
    if criterion == "R99":
        c = rows[rows["recall"] >= 0.99]
        return c.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, True]).iloc[0] if not c.empty else pd.Series(dtype=object)
    if criterion == "R95":
        c = rows[rows["recall"] >= 0.95]
        return c.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, True]).iloc[0] if not c.empty else pd.Series(dtype=object)
    return pd.Series(dtype=object)


def main():
    datasets = [
        {
            "dataset": "Theobald_2021",
            "csv": r"MODEL_WORKDIR_PLACEHOLDER\data\education_psych_screening_2024\processed\Theobald_2021_processed.csv",
            "criteria": r"MODEL_WORKDIR_PLACEHOLDER\templates\education_psych_screening_2024\theobald_short_criteria.txt",
            "expected_include": 240,
            "mapping": {"title":"title", "abstract":"abstract", "label":"label_int", "label_fallback":"label_original", "record_id":"record_id"},
            "doc_mode": "title_abstract",
        },
        {
            "dataset": "Anmarkrud_2022",
            "csv": r"MODEL_WORKDIR_PLACEHOLDER\data\education_psych_screening_2024\processed\Anmarkrud_2022_processed.csv",
            "criteria": r"MODEL_WORKDIR_PLACEHOLDER\templates\education_psych_screening_2024\anmarkrud_short_criteria.txt",
            "expected_include": 212,
            "mapping": {"title":"title", "abstract":"abstract", "label":"label_int", "label_fallback":"label_original", "record_id":"record_id"},
            "doc_mode": "title_abstract",
        },
        {
            "dataset": "Chan_CD011218",
            "csv": r"MODEL_WORKDIR_PLACEHOLDER\data\chan_2024\processed\CD011218_processed.csv",
            "criteria": r"MODEL_WORKDIR_PLACEHOLDER\templates\chan_2024\chan_review_title_abstract_with_criteria.txt",
            "expected_include": 14,
            "mapping": {"title_abstract":"title_abstract", "label":"label_int", "label_fallback":"label_original", "record_id":"record_id", "review_data":"review_data"},
            "doc_mode": "title_abstract_single",
        },
    ]

    summary_rows, op_rows, sweep_rows, pred_rows, audit_rows, missing_rows = [], [], [], [], [], []
    success_count = 0

    for ds in datasets:
        name, csv_path, criteria_path = ds["dataset"], Path(ds["csv"]), Path(ds["criteria"])
        mp, expected_include = ds["mapping"], ds["expected_include"]

        if not csv_path.exists() or not criteria_path.exists():
            missing_rows.append({"dataset": name, "reason": "csv_or_criteria_not_found", "csv_file": str(csv_path), "criteria_file": str(criteria_path), "columns_found": "", "needed_columns": "mapped columns", "notes": ""})
            continue

        df = pd.read_csv(csv_path)
        cols = set(df.columns)

        # mapped columns
        rid_col = mp.get("record_id") if mp.get("record_id") in cols else None
        label_col = mp.get("label") if mp.get("label") in cols else None
        fallback_col = mp.get("label_fallback") if mp.get("label_fallback") in cols else None

        if ds["doc_mode"] == "title_abstract":
            title_col = mp.get("title") if mp.get("title") in cols else None
            abstract_col = mp.get("abstract") if mp.get("abstract") in cols else None
            if not title_col or not abstract_col or not label_col:
                missing_rows.append({"dataset": name, "reason": "missing_required_columns", "csv_file": str(csv_path), "criteria_file": str(criteria_path), "columns_found": ", ".join(df.columns), "needed_columns": "title, abstract, label_int", "notes": ""})
                audit_rows.append({"dataset": name, "csv_file_used": str(csv_path), "all_columns": ", ".join(df.columns), "title_column": title_col or "", "abstract_column": abstract_col or "", "label_column": label_col or "", "record_id_column": rid_col or "", "criteria_file_used": str(criteria_path), "criteria_preview_first_300_chars": criteria_path.read_text(encoding="utf-8", errors="ignore")[:300], "query_preview_first_300_chars": "", "status": "failed:missing_required_columns", "label_positive_value_used": "", "label_polarity_check": "", "expected_n_include": expected_include, "observed_n_include": "", "query_length_tokens": ""})
                continue
            doc_series = df[title_col].fillna("").astype(str) + " " + df[abstract_col].fillna("").astype(str)
        else:
            ta_col = mp.get("title_abstract") if mp.get("title_abstract") in cols else None
            if not ta_col or not label_col:
                missing_rows.append({"dataset": name, "reason": "missing_required_columns", "csv_file": str(csv_path), "criteria_file": str(criteria_path), "columns_found": ", ".join(df.columns), "needed_columns": "title_abstract, label_int", "notes": ""})
                audit_rows.append({"dataset": name, "csv_file_used": str(csv_path), "all_columns": ", ".join(df.columns), "title_column": ta_col or "", "abstract_column": "", "label_column": label_col or "", "record_id_column": rid_col or "", "criteria_file_used": str(criteria_path), "criteria_preview_first_300_chars": criteria_path.read_text(encoding="utf-8", errors="ignore")[:300], "query_preview_first_300_chars": "", "status": "failed:missing_required_columns", "label_positive_value_used": "", "label_polarity_check": "", "expected_n_include": expected_include, "observed_n_include": "", "query_length_tokens": ""})
                continue
            doc_series = df[ta_col].fillna("").astype(str)
            title_col, abstract_col = ta_col, None

        # label polarity check using label_int
        label_s = df[label_col]
        # normalize numeric-like
        label_num = pd.to_numeric(label_s, errors="coerce")
        polarity_note = ""
        label_positive_value_used = ""
        y_true = None

        if label_num.notna().all() and set(label_num.dropna().astype(int).unique()).issubset({0,1}):
            n1 = int((label_num.astype(int) == 1).sum())
            n0 = int((label_num.astype(int) == 0).sum())
            if n1 == expected_include:
                y_true = (label_num.astype(int) == 1).astype(int)
                label_positive_value_used = "label_int=1"
                polarity_note = f"pass:ones={n1}"
            elif n0 == expected_include:
                y_true = (label_num.astype(int) == 0).astype(int)
                label_positive_value_used = "label_int=0"
                polarity_note = f"pass:zeros={n0}"
            else:
                polarity_note = f"fail:ones={n1},zeros={n0},expected={expected_include}"

        if y_true is None and fallback_col:
            norm = df[fallback_col].apply(normalize_from_original)
            if norm.notna().all():
                obs = int((norm == 1).sum())
                if obs == expected_include:
                    y_true = norm.astype(int)
                    label_positive_value_used = "label_original_mapped"
                    polarity_note = f"fallback_pass:observed={obs}"
                else:
                    polarity_note = polarity_note + f";fallback_mismatch={obs}"

        if y_true is None:
            missing_rows.append({"dataset": name, "reason": "label_polarity_or_mapping_failed", "csv_file": str(csv_path), "criteria_file": str(criteria_path), "columns_found": ", ".join(df.columns), "needed_columns": "valid label_int polarity or label_original mapping", "notes": polarity_note})
            audit_rows.append({"dataset": name, "csv_file_used": str(csv_path), "all_columns": ", ".join(df.columns), "title_column": title_col or "", "abstract_column": abstract_col or "", "label_column": label_col or "", "record_id_column": rid_col or "", "criteria_file_used": str(criteria_path), "criteria_preview_first_300_chars": criteria_path.read_text(encoding="utf-8", errors="ignore")[:300], "query_preview_first_300_chars": "", "status": "failed:label_polarity_or_mapping_failed", "label_positive_value_used": label_positive_value_used, "label_polarity_check": polarity_note, "expected_n_include": expected_include, "observed_n_include": "", "query_length_tokens": ""})
            continue

        criteria_raw = criteria_path.read_text(encoding="utf-8", errors="ignore")
        query_text = clean_query(criteria_raw)
        if name == "Chan_CD011218" and mp.get("review_data") in cols:
            rv = df[mp["review_data"]].dropna().astype(str)
            rv = rv[rv.str.strip() != ""]
            if len(rv) > 0:
                query_text = (query_text + "\n" + rv.iloc[0]).strip()

        query_tokens = simple_tokenize(query_text)
        doc_series = doc_series.fillna("").astype(str).str.strip()
        corpus_tokens = [simple_tokenize(x) for x in doc_series.tolist()]

        scores = bm25_scores(corpus_tokens, query_tokens)
        y_true_arr = y_true.to_numpy(dtype=int)

        auroc = binary_auroc(y_true_arr, scores) if len(np.unique(y_true_arr)) > 1 else np.nan
        ap = average_precision_manual(y_true_arr, scores) if len(np.unique(y_true_arr)) > 1 else np.nan

        rows = []
        for thr in np.unique(scores):
            m = compute_metrics_at_threshold(y_true_arr, scores, float(thr))
            m["dataset"] = name
            rows.append(m)
        sweep_df = pd.DataFrame(rows).sort_values("threshold", ascending=False).reset_index(drop=True)

        for op_name in ["best_f1", "FN0", "R99", "R95"]:
            op = choose_best(sweep_df, op_name)
            base = {"dataset": name, "method": "BM25", "operating_point": op_name, "n_samples": int(len(y_true_arr)), "n_include": int((y_true_arr == 1).sum()), "n_exclude": int((y_true_arr == 0).sum())}
            if op.empty:
                op_rows.append({**base, "threshold": np.nan, "recall": np.nan, "precision": np.nan, "specificity": np.nan, "f1": np.nan, "WSS95": np.nan, "WSS99": np.nan, "work_saved_rate": np.nan, "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan})
            else:
                op_rows.append({**base, "threshold": float(op["threshold"]), "recall": float(op["recall"]), "precision": float(op["precision"]), "specificity": float(op["specificity"]), "f1": float(op["f1"]), "WSS95": float(op["WSS95"]) if not pd.isna(op["WSS95"]) else np.nan, "WSS99": float(op["WSS99"]) if not pd.isna(op["WSS99"]) else np.nan, "work_saved_rate": float(op["work_saved_rate"]), "tn": int(op["tn"]), "fp": int(op["fp"]), "fn": int(op["fn"]), "tp": int(op["tp"])})

        r95 = sweep_df[sweep_df["recall"] >= 0.95]
        r99 = sweep_df[sweep_df["recall"] >= 0.99]
        b95 = r95.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, True]).iloc[0] if not r95.empty else pd.Series(dtype=object)
        b99 = r99.sort_values(["work_saved_rate", "specificity", "threshold"], ascending=[False, False, True]).iloc[0] if not r99.empty else pd.Series(dtype=object)

        n = int(len(y_true_arr)); n_inc = int((y_true_arr == 1).sum()); n_exc = int((y_true_arr == 0).sum())
        summary_rows.append({
            "dataset": name, "n_samples": n, "n_include": n_inc, "n_exclude": n_exc, "include_prevalence": safe_div(n_inc, n),
            "AUROC": auroc, "AP": ap,
            "best_WSS95": (float(b95["work_saved_rate"] - 0.05) if not b95.empty else np.nan),
            "best_WSS95_threshold": (float(b95["threshold"]) if not b95.empty else np.nan),
            "best_WSS95_recall": (float(b95["recall"]) if not b95.empty else np.nan),
            "best_WSS95_specificity": (float(b95["specificity"]) if not b95.empty else np.nan),
            "best_WSS95_TN": (int(b95["tn"]) if not b95.empty else np.nan),
            "best_WSS95_FP": (int(b95["fp"]) if not b95.empty else np.nan),
            "best_WSS95_FN": (int(b95["fn"]) if not b95.empty else np.nan),
            "best_WSS95_TP": (int(b95["tp"]) if not b95.empty else np.nan),
            "best_WSS99": (float(b99["work_saved_rate"] - 0.01) if not b99.empty else np.nan),
            "best_WSS99_threshold": (float(b99["threshold"]) if not b99.empty else np.nan),
            "best_WSS99_recall": (float(b99["recall"]) if not b99.empty else np.nan),
            "best_WSS99_specificity": (float(b99["specificity"]) if not b99.empty else np.nan),
            "source_csv": str(csv_path), "source_criteria": str(criteria_path), "notes": polarity_note,
        })

        rid = df[rid_col] if rid_col else pd.Series(np.arange(1, n + 1))
        pred_df = pd.DataFrame({"dataset": name, "record_id": rid, "title": df[title_col].fillna("").astype(str) if title_col else doc_series, "abstract": df[abstract_col].fillna("").astype(str) if abstract_col else "", "true_label": y_true_arr, "bm25_score": scores}).sort_values("bm25_score", ascending=False).reset_index(drop=True)
        pred_df["rank_descending"] = np.arange(1, len(pred_df) + 1)
        pred_rows.extend(pred_df.to_dict(orient="records"))

        sweep_rows.extend(sweep_df[["dataset", "threshold", "recall", "precision", "specificity", "f1", "WSS95", "WSS99", "work_saved_rate", "tn", "fp", "fn", "tp", "n_samples", "n_include", "n_exclude"]].to_dict(orient="records"))

        audit_rows.append({
            "dataset": name, "csv_file_used": str(csv_path), "all_columns": ", ".join(df.columns),
            "title_column": title_col if title_col else (mp.get("title_abstract") or ""), "abstract_column": abstract_col or "",
            "label_column": label_col or "", "record_id_column": rid_col or "",
            "criteria_file_used": str(criteria_path), "criteria_preview_first_300_chars": criteria_raw[:300],
            "query_preview_first_300_chars": query_text[:300], "status": "success",
            "label_positive_value_used": label_positive_value_used, "label_polarity_check": polarity_note,
            "expected_n_include": expected_include, "observed_n_include": n_inc, "query_length_tokens": len(query_tokens),
        })

        success_count += 1

    summary_df = pd.DataFrame(summary_rows)
    op_df = pd.DataFrame(op_rows)
    sweep_out_df = pd.DataFrame(sweep_rows)
    pred_out_df = pd.DataFrame(pred_rows)
    audit_df = pd.DataFrame(audit_rows)
    missing_df = pd.DataFrame(missing_rows)

    desktop = Path(r"USER_HOME_PLACEHOLDER\Desktop")
    hs_dirs = [d for d in desktop.iterdir() if d.is_dir() and d.name.startswith("hidden_state")]
    hs_root = hs_dirs[0] if hs_dirs else desktop
    stage3_dirs = [d for d in hs_root.iterdir() if d.is_dir() and d.name.startswith("03")]
    stage3 = stage3_dirs[0] if stage3_dirs else (hs_root / "03_workspace")
    out_path = stage3 / "01_current_tables" / "bm25_baseline_results_v3.xlsx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="bm25_dataset_summary", index=False)
        op_df.to_excel(writer, sheet_name="bm25_operating_points", index=False)
        sweep_out_df.to_excel(writer, sheet_name="bm25_threshold_sweep", index=False)
        pred_out_df.to_excel(writer, sheet_name="bm25_prediction_scores", index=False)
        audit_df.to_excel(writer, sheet_name="input_column_audit", index=False)
        missing_df.to_excel(writer, sheet_name="missing_inputs", index=False)

        wb = writer.book
        from openpyxl.styles import Font
        from openpyxl.formatting.rule import ColorScaleRule

        int_like = {"tn", "fp", "fn", "tp", "n_samples", "n_include", "n_exclude", "n_pred_include", "n_pred_exclude", "best_WSS95_TN", "best_WSS95_FP", "best_WSS95_FN", "best_WSS95_TP", "rank_descending", "true_label", "expected_n_include", "observed_n_include", "query_length_tokens"}

        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True)
            headers = [cell.value for cell in ws[1]]
            cidx = {h: i + 1 for i, h in enumerate(headers) if h is not None}
            for h, i in cidx.items():
                letter = ws.cell(row=1, column=i).column_letter
                for r in range(2, ws.max_row + 1):
                    cell = ws[f"{letter}{r}"]
                    if h in int_like:
                        cell.number_format = "0"
                    elif h == "include_prevalence":
                        cell.number_format = "0.0%"
                    elif isinstance(cell.value, (int, float)):
                        cell.number_format = "0.000"
            if "WSS95" in cidx and ws.max_row >= 2:
                letter = ws.cell(row=1, column=cidx["WSS95"]).column_letter
                ws.conditional_formatting.add(
                    f"{letter}2:{letter}{ws.max_row}",
                    ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"),
                )

    print("=== BM25 baseline v3 summary ===")
    print(f"success_datasets={success_count} / {len(datasets)}")
    if not summary_df.empty:
        for _, r in summary_df.iterrows():
            print(f"{r['dataset']}: n={int(r['n_samples'])}, include={int(r['n_include'])}, exclude={int(r['n_exclude'])}, prevalence={r['include_prevalence']:.3f}, AUROC={r['AUROC']:.3f}, AP={r['AP']:.3f}, best_WSS95={(r['best_WSS95'] if pd.notna(r['best_WSS95']) else float('nan')):.3f}, best_WSS99={(r['best_WSS99'] if pd.notna(r['best_WSS99']) else float('nan')):.3f}")

    if not audit_df.empty:
        for _, r in audit_df.iterrows():
            print(f"label_polarity_check[{r['dataset']}]={r['label_polarity_check']}; positive_used={r['label_positive_value_used']}")

    if not missing_df.empty:
        print("failed_datasets:")
        for _, r in missing_df.iterrows():
            print(f"- {r['dataset']}: {r['reason']} ({r.get('notes','')})")
    else:
        print("failed_datasets: none")

    any_wss95 = False
    if not summary_df.empty and "best_WSS95" in summary_df.columns:
        s = summary_df["best_WSS95"].dropna()
        any_wss95 = bool((s > 0.5).any()) if len(s) else False
    print(f"any_dataset_WSS95_gt_0.5={any_wss95}")
    print(f"output_file={out_path}")


if __name__ == "__main__":
    main()
