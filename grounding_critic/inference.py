"""Score CQ/triple pairs and annotate NeOn-GPT conceptual-model JSON."""

import argparse
from copy import deepcopy
import json
from pathlib import Path


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts_grounding"


def parse_conceptual_model(content):
    """Validate the CQ/triple structure without changing text or other fields."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Conceptual model is not valid JSON: {exc}") from exc
    if not isinstance(content, list):
        raise ValueError("Conceptual model must be a JSON array of CQ objects")
    for cq_index, block in enumerate(content):
        location = f"CQ block {cq_index}"
        if not isinstance(block, dict):
            raise ValueError(f"{location} must be an object")
        if not isinstance(block.get("cq"), str) or not block["cq"].strip():
            raise ValueError(f"{location}.cq must be a nonempty string")
        if not isinstance(block.get("triples"), list):
            raise ValueError(f"{location}.triples must be an array")
        for triple_index, triple in enumerate(block["triples"]):
            location = f"CQ block {cq_index}, triple {triple_index}"
            if not isinstance(triple, dict):
                raise ValueError(f"{location} must be an object")
            for field in ("subject", "predicate", "object"):
                if not isinstance(triple.get(field), str) or not triple[field].strip():
                    raise ValueError(f"{location}.{field} must be a nonempty string")
    return content


class GroundingCritic:
    """Load one saved classifier and reuse it for batched predictions.

    grounding_score is P(class 1 | CQ, triple), including for label-0 triples.
    """

    def __init__(self, artifacts_dir=None, *, threshold=0.5, batch_size=8, device=None):
        if not 0 <= threshold <= 1:
            raise ValueError("Grounding threshold must be between 0 and 1")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("Grounding batch size must be a positive integer")
        artifacts_dir = Path(artifacts_dir or DEFAULT_ARTIFACTS_DIR).resolve()
        model_dir = artifacts_dir / "model"
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Grounding checkpoint directory not found: {model_dir}. "
                "Provide the artifacts_grounding directory containing model/ and run_config.json."
            )
        config = json.loads((artifacts_dir / "run_config.json").read_text(encoding="utf-8"))
        self.max_length = config["max_length"]
        self.threshold = threshold
        self.batch_size = batch_size

        # Keep schema validation and --help usable without ML dependencies.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, fix_mistral_regex=False, local_files_only=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True,
        )
        if self.model.config.num_labels != 2:
            raise ValueError("Grounding checkpoint must be a binary classifier with classes 0 and 1")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, rows):
        """Return a label and P(class 1) for each training-format input row."""
        import torch

        if __package__:
            from .modeling import model_inputs
        else:
            from modeling import model_inputs

        predictions = []
        with torch.inference_mode():
            for start in range(0, len(rows), self.batch_size):
                questions, triples = zip(*(model_inputs(row) for row in rows[start:start + self.batch_size]))
                inputs = self.tokenizer(
                    list(questions), list(triples), padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                scores = torch.softmax(self.model(**inputs).logits.float(), dim=-1)[:, 1].cpu().tolist()
                predictions.extend({
                    "grounding_label": int(score >= self.threshold),
                    "grounding_score": score,
                } for score in scores)
        return predictions

    def annotate(self, content):
        """Return a copy with per-triple predictions; preserve CQ provenance."""
        annotated = deepcopy(parse_conceptual_model(content))
        rows, destinations = [], []
        for block in annotated:
            for triple in block["triples"]:
                rows.append({
                    "competency_question": block["cq"],
                    "subject": triple["subject"],
                    "relation": triple["predicate"],
                    "object": triple["object"],
                })
                destinations.append(triple)
        for triple, prediction in zip(destinations, self.predict(rows), strict=True):
            triple.update(prediction)
        return annotated


def save_grounded_model(content, output_path):
    """Save enriched JSON with Unicode CQ text preserved."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON array file (.json or .txt)")
    parser.add_argument("--output", type=Path, help="Defaults to <input_stem>_grounded.json beside the input")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", help="Torch device, e.g. cpu or cuda; defaults to automatic selection")
    args = parser.parse_args()
    output_path = args.output or args.input.with_name(f"{args.input.stem}_grounded.json")
    try:
        content = parse_conceptual_model(args.input.read_text(encoding="utf-8-sig"))
        critic = GroundingCritic(
            args.artifacts_dir, threshold=args.threshold,
            batch_size=args.batch_size, device=args.device,
        )
        annotated = critic.annotate(content)
        save_grounded_model(annotated, output_path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Grounding failed: {exc}\n")
    count = sum(len(block["triples"]) for block in annotated)
    print(f"Scored {count} CQ/triple pairs; saved {output_path}")


if __name__ == "__main__":
    main()
