"""
This script is a public-safe reference implementation for conditional end-to-end reruns.
It may require users to adapt dataset column names, local model access, and compute-specific settings.

The script extracts final-layer hidden-state representations from the last non-padding token
of each tokenized input sequence. It is designed for users who independently obtain the
source datasets, configure access to Meta-Llama-3.1-8B-Instruct, and run extraction in a
suitable compute environment.

Expected output files in the user-provided output directory:
- X_hidden_states.npy
- y_labels.npy
- metadata.csv
- extraction_summary.json

The metadata output is intentionally public-safe in structure: it records identifiers,
labels, token counts, truncation flags, and hashes, but does not write title or abstract
text into the metadata file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import string
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"


class PlaceholderDict(dict):
    def __missing__(self, key: str) -> str:
        raise KeyError(
            f"Template placeholder '{key}' was not provided. "
            "Adapt text_columns or dataset preprocessing to match the template."
        )


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract final-layer last-token hidden states from a screening CSV.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--input_csv", type=str, default=None, help="Path to the source CSV.")
    parser.add_argument("--template_file", type=str, default=None, help="Path to the prompt template text file.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for extracted outputs.")
    parser.add_argument("--model_name", type=str, default=None, help="Model name or local model path.")
    parser.add_argument("--max_length", type=int, default=None, help="Maximum token length. Default is 4096.")
    parser.add_argument("--label_column", type=str, default=None, help="Label column name.")
    parser.add_argument("--record_id_column", type=str, default=None, help="Record identifier column name.")
    parser.add_argument("--device", type=str, default=None, help="Torch device override, e.g. cuda:0 or cpu.")
    parser.add_argument("--local_files_only", action="store_true", help="Require model/tokenizer to be available locally.")
    parser.add_argument("--load_in_4bit", action="store_true", help="Request 4-bit model loading when supported.")
    parser.add_argument("--trust_remote_code", action="store_true", help="Forward trust_remote_code=True to transformers.")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        choices=["auto", "float16", "bfloat16", "float32"],
        default=None,
        help="Model torch dtype.",
    )
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.config:
        cfg = load_yaml(Path(args.config))

    cfg.setdefault("model_name", DEFAULT_MODEL_NAME)
    cfg.setdefault("max_length", 4096)
    cfg.setdefault("prompt_type", "short_criteria")
    cfg.setdefault("hidden_state_layer", "final")
    cfg.setdefault("token_position", "last_token")
    cfg.setdefault("text_columns", {})
    cfg.setdefault("label_column", "label")
    cfg.setdefault("record_id_column", "record_id")
    cfg.setdefault("local_files_only", False)
    cfg.setdefault("load_in_4bit", False)
    cfg.setdefault("trust_remote_code", False)
    cfg.setdefault("torch_dtype", "auto")

    overrides = {
        "input_csv": args.input_csv,
        "template_file": args.template_file,
        "output_dir": args.output_dir,
        "model_name": args.model_name,
        "max_length": args.max_length,
        "label_column": args.label_column,
        "record_id_column": args.record_id_column,
        "device": args.device,
        "torch_dtype": args.torch_dtype,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    if args.local_files_only:
        cfg["local_files_only"] = True
    if args.load_in_4bit:
        cfg["load_in_4bit"] = True
    if args.trust_remote_code:
        cfg["trust_remote_code"] = True

    required = ["input_csv", "template_file", "output_dir"]
    missing = [key for key in required if not cfg.get(key)]
    if missing:
        raise ValueError(f"Missing required configuration values: {missing}")
    return cfg


def resolve_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


def get_device(device_override: str | None) -> torch.device:
    if device_override:
        return torch.device(device_override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_template_placeholders(template_text: str) -> list[str]:
    formatter = string.Formatter()
    names: list[str] = []
    for _, field_name, _, _ in formatter.parse(template_text):
        if field_name:
            names.append(field_name)
    return sorted(set(names))


def build_prompt(template_text: str, row: pd.Series, text_columns: dict[str, str]) -> str:
    mapping: dict[str, str] = {}
    for placeholder, column_name in text_columns.items():
        if column_name not in row.index:
            raise KeyError(f"Column '{column_name}' for placeholder '{placeholder}' was not found in the input CSV.")
        value = row[column_name]
        mapping[placeholder] = "" if pd.isna(value) else str(value)
    return template_text.format_map(PlaceholderDict(mapping))


def normalize_label(value: Any) -> int:
    if pd.isna(value):
        raise ValueError("Encountered missing label value.")
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return int(value)
    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    text = str(value).strip().lower()
    positive = {"1", "include", "included", "yes", "true", "y", "positive"}
    negative = {"0", "exclude", "excluded", "no", "false", "n", "negative"}
    if text in positive:
        return 1
    if text in negative:
        return 0
    raise ValueError(f"Could not normalize label value: {value!r}")


def compute_input_hash(model_name: str, template_text: str, prompt_text: str, max_length: int) -> str:
    payload = {
        "model_name": model_name,
        "template_text": template_text,
        "prompt_text": prompt_text,
        "max_length": max_length,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_model_and_tokenizer(cfg: dict[str, Any], device: torch.device):
    model_name = cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=bool(cfg.get("local_files_only", False)),
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "local_files_only": bool(cfg.get("local_files_only", False)),
        "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
        "low_cpu_mem_usage": True,
    }
    dtype = resolve_dtype(str(cfg.get("torch_dtype", "auto")).lower())
    if dtype != "auto":
        model_kwargs["torch_dtype"] = dtype
    if cfg.get("load_in_4bit", False):
        model_kwargs["load_in_4bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.to(device)
    model.eval()
    model.config.use_cache = False
    return tokenizer, model


def extract_last_token_hidden_state(
    text: str,
    tokenizer,
    model,
    device: torch.device,
    max_length: int,
) -> tuple[np.ndarray, int, bool]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    attention_mask = encoded["attention_mask"]
    n_tokens = int(attention_mask[0].sum().item())
    truncated = int(encoded["input_ids"].shape[1]) >= max_length
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        outputs = model(
            **encoded,
            output_hidden_states=True,
            use_cache=False,
        )

    last_layer = outputs.hidden_states[-1]
    last_token_index = int(encoded["attention_mask"][0].sum().item()) - 1
    vector = last_layer[0, last_token_index, :].detach().float().cpu().numpy()
    return vector, n_tokens, truncated


def main() -> None:
    args = parse_args()
    cfg = merge_config(args)

    if str(cfg.get("hidden_state_layer", "final")).lower() != "final":
        raise ValueError("This reference implementation supports hidden_state_layer=final only.")
    if str(cfg.get("token_position", "last_token")).lower() != "last_token":
        raise ValueError("This reference implementation supports token_position=last_token only.")

    input_csv = Path(cfg["input_csv"])
    template_file = Path(cfg["template_file"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    template_text = template_file.read_text(encoding="utf-8")
    placeholders = load_template_placeholders(template_text)

    text_columns = dict(cfg.get("text_columns", {}))
    missing_placeholders = [name for name in placeholders if name not in text_columns]
    if missing_placeholders:
        raise ValueError(
            "Template placeholders are missing from text_columns: "
            f"{missing_placeholders}. Adapt the config template to your local dataset."
        )

    label_column = str(cfg["label_column"])
    record_id_column = str(cfg["record_id_column"])
    missing_columns = [col for col in list(text_columns.values()) + [label_column, record_id_column] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Input CSV is missing required columns: {sorted(set(missing_columns))}")

    device = get_device(cfg.get("device"))
    tokenizer, model = load_model_and_tokenizer(cfg, device)

    features: list[np.ndarray] = []
    labels: list[int] = []
    metadata_rows: list[dict[str, Any]] = []
    max_length = int(cfg["max_length"])

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting hidden states"):
        prompt_text = build_prompt(template_text, row, text_columns)
        vector, n_tokens, truncated = extract_last_token_hidden_state(
            text=prompt_text,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=max_length,
        )
        label_int = normalize_label(row[label_column])
        record_id = row[record_id_column]

        features.append(vector)
        labels.append(label_int)
        metadata_rows.append(
            {
                "record_id": record_id,
                "label_int": label_int,
                "n_tokens": n_tokens,
                "truncated": bool(truncated),
                "input_sha256": compute_input_hash(cfg["model_name"], template_text, prompt_text, max_length),
                "model_name": cfg["model_name"],
                "prompt_type": cfg.get("prompt_type", ""),
                "max_length": max_length,
                "hidden_state_layer": "final",
                "token_position": "last_token",
            }
        )

    x_path = output_dir / "X_hidden_states.npy"
    y_path = output_dir / "y_labels.npy"
    metadata_path = output_dir / "metadata.csv"
    summary_path = output_dir / "extraction_summary.json"

    np.save(x_path, np.vstack(features))
    np.save(y_path, np.asarray(labels, dtype=np.int64))
    pd.DataFrame(metadata_rows).to_csv(metadata_path, index=False, encoding="utf-8-sig")

    summary = {
        "n_records": len(metadata_rows),
        "hidden_size": int(features[0].shape[0]) if features else 0,
        "model_name": cfg["model_name"],
        "max_length": max_length,
        "prompt_type": cfg.get("prompt_type", ""),
        "hidden_state_layer": "final",
        "token_position": "last_token",
        "output_files": {
            "X_hidden_states": str(x_path.name),
            "y_labels": str(y_path.name),
            "metadata": str(metadata_path.name),
        },
        "note": (
            "This public-safe reference implementation may require users to adapt dataset column names, "
            "template placeholders, model access, and compute-specific settings."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
