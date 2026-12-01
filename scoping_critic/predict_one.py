#!/usr/bin/env python3
"""Classify a new evidence/triple pair or one saved held-out test record."""

import argparse
import json
from pathlib import Path

from runtime import HERE, artifact_path

from torch.utils.data import DataLoader

from data import load_saved_splits
from modeling import CriticDataset, WindowCollator, load_trained, model_inputs, predict, seed_everything, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--test-index", type=int, help="Zero-based held-out index; defaults to zero when no new text is supplied")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source-text", help="Instance evidence text")
    sources.add_argument("--source-file", type=Path, help="UTF-8 file containing instance evidence")
    parser.add_argument("--subject")
    parser.add_argument("--relation")
    parser.add_argument("--object")
    args = parser.parse_args()
    output_dir = artifact_path(args.output_dir)
    config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))
    supplied = [args.subject is not None, args.relation is not None, args.object is not None,
                args.source_text is not None or args.source_file is not None]
    if any(supplied):
        if not all(supplied) or args.test_index is not None:
            parser.error("Supply --subject, --relation, --object and one source argument together, without --test-index")
        evidence = args.source_text if args.source_file is None else args.source_file.read_text(encoding="utf-8-sig")
        row = {"subject": args.subject, "relation": args.relation, "object": args.object, "instance_source_text": evidence}
        source = "new_record"
    else:
        rows, assignments = load_saved_splits(config, output_dir)
        test = [row for row in rows if assignments[row["row_id"]] == "test"]
        index = args.test_index if args.test_index is not None else 0
        if not 0 <= index < len(test):
            parser.error(f"--test-index must be between 0 and {len(test) - 1}")
        row, source = test[index], "held_out_test"
    try:
        evidence, claim = model_inputs(row)
    except ValueError as exc:
        parser.error(str(exc))
    seed_everything(config["seed"], config["cpu_threads"])
    device = select_device(args.device)
    tokenizer, model = load_trained(output_dir / "model")
    model.to(device)
    dataset = CriticDataset([row], tokenizer, config["max_length"], config["evidence_stride"])
    loader = DataLoader(dataset, batch_size=1, collate_fn=WindowCollator(tokenizer))
    _, predictions, probabilities = predict(model, loader, device)
    result = {"source": source, "row_id": row.get("row_id"), "claim": claim,
              "subject": row["subject"], "relation": row["relation"], "object": row["object"],
              "predicted_label": predictions[0], "predicted_class": "supported" if predictions[0] else "unsupported",
              "probability_unsupported": 1 - probabilities[0], "probability_supported": probabilities[0],
              "window_count": len(dataset.encodings[0]), "device": str(device)}
    if "Label" in row:
        result.update({"gold_label": row["Label"], "correct": predictions[0] == row["Label"]})
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
