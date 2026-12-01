#!/usr/bin/env python3
"""Evaluate the saved best checkpoint on its immutable held-out test split."""

import argparse
import csv
import json
from pathlib import Path

from runtime import HERE, artifact_path, write_json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader

from data import input_key, load_saved_splits
from modeling import CriticDataset, WindowCollator, load_trained, predict, seed_everything, select_device

CLASS_NAMES = ["unsupported", "supported"]


def classification_metrics(gold, predicted):
    report = classification_report(gold, predicted, labels=[0, 1], target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    return {"count": len(gold), "accuracy": float(accuracy_score(gold, predicted)),
            "precision_macro": report["macro avg"]["precision"], "recall_macro": report["macro avg"]["recall"],
            "f1_macro": report["macro avg"]["f1-score"], "classification_report": report,
            "confusion_matrix": confusion_matrix(gold, predicted, labels=[0, 1]).tolist(),
            "confusion_matrix_labels": [0, 1], "decision_threshold": 0.5}


def evaluate_model(config, output_dir, split="test", device_name="auto"):
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test")
    output_dir = artifact_path(output_dir)
    rows, assignments = load_saved_splits(config, output_dir)
    checkpoint = json.loads((output_dir / "best_checkpoint.json").read_text(encoding="utf-8"))
    summary = json.loads((output_dir / "split_summary.json").read_text(encoding="utf-8"))
    if checkpoint["dataset_sha256"] != summary["dataset_sha256"]:
        raise ValueError("Checkpoint and dataset fingerprints differ")
    model_dir = output_dir / "model"
    saved_preprocessing = json.loads((model_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
    if saved_preprocessing != {key: config[key] for key in ("max_length", "evidence_stride")}:
        raise ValueError("Preprocessing differs from the saved checkpoint")
    selected = [row for row in rows if assignments[row["row_id"]] == split]
    seed_everything(config["seed"], config["cpu_threads"])
    device = select_device(device_name)
    tokenizer, model = load_trained(model_dir)
    model.to(device)
    dataset = CriticDataset(selected, tokenizer, config["max_length"], config["evidence_stride"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, collate_fn=WindowCollator(tokenizer), num_workers=0)
    gold, predicted, probabilities = predict(model, loader, device)
    metrics = classification_metrics(gold, predicted)
    metrics.update({"split": split, "device": str(device), "selected_epoch": checkpoint["epoch"],
                    "dataset_sha256": summary["dataset_sha256"], "preprocessing": dataset.summary()})
    write_json(output_dir / f"{split}_metrics.json", metrics)
    # Preserve requested row-weighted metrics, and expose duplicate-insensitive scores separately.
    seen, unique = set(), []
    for index, row in enumerate(selected):
        key = input_key(row)
        if key not in seen:
            unique.append(index)
            seen.add(key)
    write_json(output_dir / f"{split}_unique_input_metrics.json",
               classification_metrics([gold[i] for i in unique], [predicted[i] for i in unique]))
    # A one-feature baseline quantifies the observed label/length shortcut. Fit on training only.
    train_rows = [row for row in rows if assignments[row["row_id"]] == "train"]
    baseline = DecisionTreeClassifier(max_depth=1, random_state=config["seed"])
    baseline.fit([[len(row["instance_source_text"].split())] for row in train_rows], [row["Label"] for row in train_rows])
    baseline_pred = baseline.predict([[len(row["instance_source_text"].split())] for row in selected]).tolist()
    baseline_metrics = classification_metrics(gold, baseline_pred)
    baseline_metrics.update({"model": "training_only_word_count_decision_stump", "word_count_threshold": float(baseline.tree_.threshold[0]),
                             "fit_split": "train", "interpretation": "Diagnostic for evidence-length confounding; no validation/test fitting or threshold selection."})
    write_json(output_dir / f"{split}_length_baseline_metrics.json", baseline_metrics)
    columns = ["count", "accuracy", "precision_macro", "recall_macro", "f1_macro"]
    with (output_dir / f"{split}_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", *columns])
        writer.writeheader()
        writer.writerow(dict(model="scoping_critic", **{key: metrics[key] for key in columns}))
        writer.writerow(dict(model="length_only_baseline", **{key: baseline_metrics[key] for key in columns}))
    report = metrics["classification_report"]
    with (output_dir / f"{split}_classification_report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for key in (*CLASS_NAMES, "macro avg", "weighted avg"):
            item = report[key]
            writer.writerow([key, item["precision"], item["recall"], item["f1-score"], item["support"]])
        writer.writerow(["accuracy", "", "", metrics["accuracy"], len(selected)])
    text_report = classification_report(gold, predicted, labels=[0, 1], target_names=CLASS_NAMES, digits=4, zero_division=0)
    (output_dir / f"{split}_classification_report.txt").write_text(text_report, encoding="utf-8")
    matrix = metrics["confusion_matrix"]
    with (output_dir / f"{split}_confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", "0_unsupported", "1_supported"])
        writer.writerows([[f"{label}_{CLASS_NAMES[label]}", *values] for label, values in enumerate(matrix)])
    with (output_dir / "splits.csv").open(encoding="utf-8", newline="") as handle:
        groups = {int(item["row_id"]): item["group_id"] for item in csv.DictReader(handle)}
    fields = ["row_id", "group_id", "Label", "predicted_label", "probability_unsupported", "probability_supported",
              "length_baseline_prediction", "window_count", "subject", "relation", "object", "instance_source_text"]
    with (output_dir / f"{split}_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (row, prediction, probability) in enumerate(zip(selected, predicted, probabilities)):
            writer.writerow(dict(row_id=row["row_id"], group_id=groups[row["row_id"]], Label=row["Label"], predicted_label=prediction,
                                 probability_unsupported=1 - probability, probability_supported=probability,
                                 length_baseline_prediction=baseline_pred[index], window_count=len(dataset.encodings[index]),
                                 **{key: row[key] for key in fields[-4:]}))
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
             xlabel="Predicted label", ylabel="True label", title=f"Scoping critic: {split} confusion matrix")
    maximum = max(max(values) for values in matrix)
    for i in (0, 1):
        for j in (0, 1):
            axis.text(j, i, str(matrix[i][j]), ha="center", va="center", color="white" if matrix[i][j] > maximum / 2 else "black")
    figure.tight_layout()
    figure.savefig(output_dir / f"{split}_confusion_matrix.png", dpi=180)
    plt.close(figure)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    output_dir = artifact_path(args.output_dir)
    config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    metrics = evaluate_model(config, output_dir, args.split, args.device)
    print(json.dumps({key: metrics[key] for key in ("count", "device", "accuracy", "precision_macro", "recall_macro", "f1_macro", "confusion_matrix")}, indent=2))


if __name__ == "__main__":
    main()
