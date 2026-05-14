"""Public-release copy prepared for repository upload.
Users should edit any remaining placeholder paths before running scripts that depend on local data.
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def resolve_path(root: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else root / path


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_run_dir(runs_dir: Path, experiment_name: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = runs_dir / f"{ts}_{experiment_name}_shuffle_control"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    root = Path.cwd()
    config_path = resolve_path(root, args.config)
    cfg = load_yaml(config_path)

    x_path = resolve_path(root, cfg["input"]["X_path"])
    y_path = resolve_path(root, cfg["input"]["y_path"])
    if not x_path.exists():
        raise FileNotFoundError(f"X file not found: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"y file not found: {y_path}")

    X = np.load(x_path)
    y = np.load(y_path)
    if len(X) != len(y):
        raise ValueError(f"X/y row mismatch: {len(X)} vs {len(y)}")

    runs_dir = resolve_path(root, cfg["output"]["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = create_run_dir(runs_dir, cfg["experiment_name"])
    shutil.copy2(config_path, run_dir / "config.yaml")
    shutil.copy2(Path(__file__).resolve(), run_dir / "script_snapshot.py")

    model_cfg = cfg["model"]
    cv_cfg = cfg["cv"]
    rng = np.random.default_rng(int(model_cfg.get("random_state", 42)))
    y_shuffled = y.copy()
    rng.shuffle(y_shuffled)

    steps = []
    if bool(model_cfg.get("standardize", True)):
        steps.append(("scaler", StandardScaler()))
    steps.append(
        (
            "logreg",
            LogisticRegression(
                penalty="l2",
                C=float(model_cfg.get("C", 1.0)),
                solver=model_cfg.get("solver", "liblinear"),
                class_weight=model_cfg.get("class_weight", "balanced"),
                max_iter=int(model_cfg.get("max_iter", 1000)),
                random_state=int(model_cfg.get("random_state", 42)),
            ),
        )
    )

    skf = StratifiedKFold(
        n_splits=int(cv_cfg["n_splits"]),
        shuffle=bool(cv_cfg["shuffle"]),
        random_state=int(cv_cfg["random_state"]),
    )

    y_pred_all = np.zeros_like(y_shuffled)
    y_prob_all = np.zeros(len(y_shuffled), dtype=float)

    for train_idx, test_idx in skf.split(X, y_shuffled):
        clf = Pipeline(steps)
        clf.fit(X[train_idx], y_shuffled[train_idx])
        y_pred_all[test_idx] = clf.predict(X[test_idx])
        y_prob_all[test_idx] = clf.predict_proba(X[test_idx])[:, 1]

    metrics = {
        "note": "Shuffle-label negative control. Performance should be near chance.",
        "accuracy": float(accuracy_score(y_shuffled, y_pred_all)),
        "precision": float(precision_score(y_shuffled, y_pred_all, zero_division=0)),
        "recall": float(recall_score(y_shuffled, y_pred_all, zero_division=0)),
        "f1": float(f1_score(y_shuffled, y_pred_all, zero_division=0)),
        "auroc": float(roc_auc_score(y_shuffled, y_prob_all)),
        "brier_score": float(brier_score_loss(y_shuffled, y_prob_all)),
    }

    with (run_dir / "shuffle_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    run_summary = {
        "timestamp": datetime.now().isoformat(),
        "experiment_name": cfg["experiment_name"],
        "control_type": "shuffle_labels",
        "metrics_path": str(run_dir / "shuffle_metrics.json"),
        "metrics": metrics,
    }
    with (run_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(run_summary, indent=2, ensure_ascii=False))
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
