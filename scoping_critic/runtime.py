"""Keep caches and generated artifacts inside this pipeline's directory."""

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["HF_HOME"] = str(HERE / ".cache" / "huggingface")
os.environ["HF_HUB_CACHE"] = str(HERE / ".cache" / "huggingface" / "hub")
os.environ["MPLCONFIGDIR"] = str(HERE / ".cache" / "matplotlib")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def artifact_path(value):
    path = Path(value).resolve()
    if path == HERE or not path.is_relative_to(HERE):
        raise ValueError("Output directory must be a subdirectory of scoping_critic/")
    return path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fractions = [config[f"{name}_fraction"] for name in ("train", "validation", "test")]
    if any(value <= 0 for value in fractions) or abs(sum(fractions) - 1) > 1e-8:
        raise ValueError("Split fractions must be positive and sum to one")
    if not 1 <= config["max_epochs"] <= 5:
        raise ValueError("max_epochs must be between 1 and 5")
    for key in ("batch_size", "window_batch_size", "gradient_accumulation_steps", "early_stopping_patience", "split_search_trials", "cpu_threads"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < config["near_duplicate_threshold"] <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    if config["max_length"] < 16 or not 0 <= config["evidence_stride"] < config["max_length"]:
        raise ValueError("Invalid max_length/evidence_stride")
    if config["learning_rate"] <= 0 or not 0 <= config["warmup_fraction"] < 1:
        raise ValueError("Invalid learning_rate/warmup_fraction")
    return config
