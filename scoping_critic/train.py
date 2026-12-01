#!/usr/bin/env python3
"""Fine-tune an NLI scope classifier and evaluate its best validation checkpoint."""

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from runtime import HERE, artifact_path, load_config, write_json

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from data import prepare
from modeling import CriticDataset, WindowCollator, load_pretrained, predict, seed_everything, select_device


def train(config, output_dir, device_name="auto", local_files_only=False):
    output_dir = artifact_path(output_dir)
    if (output_dir / "training_log.csv").exists() or (output_dir / "model").exists():
        raise FileExistsError("Use a fresh --output-dir; existing trained runs are never overwritten")
    seed_everything(config["seed"], config["cpu_threads"])
    rows, assignments = prepare(config, output_dir)
    audit = json.loads((output_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    for warning in audit["warnings"]:
        print(f"Dataset caveat: {warning}", flush=True)
    device = select_device(device_name)
    started = datetime.now(timezone.utc).isoformat()
    write_json(output_dir / "run_status.json", {"status": "loading_pretrained_model", "started_utc": started, "device": str(device)})
    tokenizer, model = load_pretrained(config, local_files_only)
    model.to(device)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "scikit-learn", "matplotlib", "sentencepiece")},
        "resolved_model_revision": getattr(model.backbone.config, "_commit_hash", None),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "freeze_embeddings": config.get("freeze_embeddings", False),
        "determinism": "Fixed seeds, deterministic kernels where available; warn_only=True for unsupported deterministic operations. Exact cross-device/version equality is not guaranteed.",
    }
    write_json(output_dir / "environment.json", environment)
    collator = WindowCollator(tokenizer)
    datasets = {split: CriticDataset([row for row in rows if assignments[row["row_id"]] == split], tokenizer,
                                    config["max_length"], config["evidence_stride"]) for split in ("train", "validation")}
    write_json(output_dir / "preprocessing_summary.json", {split: dataset.summary() for split, dataset in datasets.items()})
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(datasets["validation"], batch_size=config["batch_size"], shuffle=False, collate_fn=collator, num_workers=0)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if "bias" in name or "LayerNorm" in name else decay).append(parameter)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config["weight_decay"]},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=config["learning_rate"], foreach=False)
    accumulation = config["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = steps_per_epoch * config["max_epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * config["warmup_fraction"]), total_steps)
    best_f1, best_epoch, stale, logs = -1.0, 0, 0, []
    write_json(output_dir / "run_status.json", {"status": "training", "started_utc": started, "device": str(device)})
    print(json.dumps({"device": str(device), "train_records": len(datasets["train"]),
                      "validation_records": len(datasets["validation"]), "optimizer_steps_per_epoch": steps_per_epoch}), flush=True)
    for epoch in range(1, config["max_epochs"] + 1):
        begin = time.monotonic()
        model.train()
        loss_sum, records_seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            batch_records = len(batch["labels"])
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss in epoch {epoch}, batch {step}")
            # Normalize by records in this accumulation group, including a partial final batch.
            group_start = (step // accumulation) * accumulation
            group_records = min(accumulation * config["batch_size"], len(datasets["train"]) - group_start * config["batch_size"])
            (loss * batch_records / group_records).backward()
            loss_sum += loss.item() * batch_records
            records_seen += batch_records
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 25 == 0:
                print(json.dumps({"epoch": epoch, "batch": step + 1, "batches": len(train_loader),
                                  "running_train_loss": loss_sum / records_seen}), flush=True)
        gold, predicted, _ = predict(model, val_loader, device)
        val_f1 = float(f1_score(gold, predicted, labels=[0, 1], average="macro", zero_division=0))
        log = {"epoch": epoch, "train_loss": loss_sum / records_seen, "validation_accuracy": float(accuracy_score(gold, predicted)),
               "validation_f1_macro": val_f1, "learning_rate": scheduler.get_last_lr()[0], "seconds": time.monotonic() - begin}
        logs.append(log)
        with (output_dir / "training_log.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(log))
            writer.writeheader()
            writer.writerows(logs)
        write_json(output_dir / "training_log.json", logs)
        print(json.dumps(log), flush=True)
        if val_f1 > best_f1 + config["early_stopping_min_delta"]:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            model_dir = output_dir / "model"
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            write_json(model_dir / "preprocessing_config.json", {key: config[key] for key in ("max_length", "evidence_stride")})
            write_json(output_dir / "best_checkpoint.json", {"epoch": epoch, "validation_f1_macro": val_f1,
                                                            "model_dir": "model", "selection_metric": "validation_f1_macro",
                                                            "dataset_sha256": audit["dataset_sha256"]})
        else:
            stale += 1
            if stale >= config["early_stopping_patience"]:
                print(f"Early stopping after epoch {epoch}; best epoch {best_epoch}", flush=True)
                break
    # Release optimizer state before loading the best checkpoint for test inference.
    del optimizer, scheduler, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    write_json(output_dir / "run_status.json", {"status": "training_complete", "started_utc": started,
                                              "device": str(device), "best_epoch": best_epoch, "best_validation_f1_macro": best_f1})
    return best_epoch, best_f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--local-files-only", action="store_true", help="Use only model files already in scoping_critic/.cache")
    parser.add_argument("--download-only", action="store_true", help="Audit/split and cache the pretrained model without training")
    args = parser.parse_args()
    config, output_dir = load_config(args.config), artifact_path(args.output_dir)
    if args.download_only:
        if (output_dir / "model").exists() or (output_dir / "training_log.csv").exists():
            parser.error("Choose a fresh output directory to protect an existing run")
        prepare(config, output_dir)
        tokenizer, model = load_pretrained(config, args.local_files_only)
        print(json.dumps({"cached_model": config["model_name"], "resolved_revision": getattr(model.backbone.config, "_commit_hash", None)}), flush=True)
        return
    if (output_dir / "model").exists() or (output_dir / "training_log.csv").exists():
        parser.error("Choose a fresh output directory to protect an existing run")
    try:
        best_epoch, best_f1 = train(config, output_dir, args.device, args.local_files_only)
        from evaluate import evaluate_model
        metrics = evaluate_model(config, output_dir, device_name=args.device)
        status = {"status": "complete", "best_epoch": best_epoch, "best_validation_f1_macro": best_f1,
                  "test_accuracy": metrics["accuracy"], "test_f1_macro": metrics["f1_macro"]}
        write_json(output_dir / "run_status.json", status)
        print(json.dumps(status, indent=2), flush=True)
    except Exception as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "run_status.json", {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
