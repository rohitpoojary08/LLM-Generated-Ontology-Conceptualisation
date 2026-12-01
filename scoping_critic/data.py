"""Audit the immutable CSV and create reproducible connected-group splits.

Only the Python standard library is needed for the audit and split CLI.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from runtime import HERE, artifact_path, load_config, write_json

SPLITS = ("train", "validation", "test")
TRIPLE = ("subject", "relation", "object")
REQUIRED = (*TRIPLE, "instance_source_text", "Label")
RELATED = ("source_original_triple", "wdv_original_verbalisation", "CQ")


class DatasetValidationError(ValueError):
    """The selected evidence/claim/label columns cannot be used consistently."""


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def input_key(row):
    return tuple(normalize(row[key]) for key in (*TRIPLE, "instance_source_text"))


def related_keys(row):
    yield ("triple", *(normalize(row[key]) for key in TRIPLE))
    yield ("instance_source_text", normalize(row["instance_source_text"]))
    for key in RELATED:
        if row.get(key, "").strip():
            # Both original verbalisation columns describe the same underlying fact.
            namespace = "fact" if key != "CQ" else "CQ"
            yield (namespace, normalize(row[key]))


def read_and_audit(dataset_path):
    path = Path(dataset_path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        raw_rows = list(reader)
    errors, warnings, rows = [], [], []
    missing = sorted(set(REQUIRED) - set(columns))
    if missing:
        errors.append({"kind": "missing_columns", "columns": missing})
    if len(columns) != len(set(columns)):
        errors.append({"kind": "duplicate_column_names"})
    if not raw_rows:
        errors.append({"kind": "empty_dataset"})
    invalid_ids = []
    for row_id, raw in enumerate(raw_rows):
        if None in raw or any(raw.get(key) is None for key in columns):
            errors.append({"kind": "malformed_csv_record", "row_id": row_id})
            invalid_ids.append(row_id)
            continue
        if missing:
            continue
        if any(not raw[key].strip() for key in REQUIRED) or raw["Label"].strip() not in {"0", "1"}:
            errors.append({"kind": "empty_required_field_or_invalid_label", "row_id": row_id})
            invalid_ids.append(row_id)
            continue
        row = dict(raw, row_id=row_id)
        row["Label"] = int(raw["Label"].strip())
        rows.append(row)
    buckets = defaultdict(list)
    for row in rows:
        buckets[input_key(row)].append(row)
    conflicts = [[row["row_id"] for row in values] for values in buckets.values()
                 if len({row["Label"] for row in values}) > 1]
    if conflicts:
        errors.append({"kind": "contradictory_labels_for_identical_inputs", "row_ids": conflicts})
    original_mismatches = []
    for row in rows:
        original = row.get("original_triple", "").strip()
        if original and [part.strip() for part in original.strip("()").split(",")] != [row[key].strip() for key in TRIPLE]:
            original_mismatches.append(row["row_id"])
    if original_mismatches:
        warnings.append("original_triple disagrees with the selected subject/relation/object columns; selected columns are authoritative.")
    duplicate_count = sum(len(values) - 1 for values in buckets.values())
    if duplicate_count:
        warnings.append(f"{duplicate_count} repeated normalized model inputs are retained with their original row weights, within indivisible split groups.")
    length_stats = {}
    for label in (0, 1):
        lengths = sorted(len(row["instance_source_text"].split()) for row in rows if row["Label"] == label)
        if lengths:
            length_stats[str(label)] = {"min_words": min(lengths), "median_words": statistics.median(lengths),
                                        "mean_words": statistics.mean(lengths), "max_words": max(lengths)}
    if set(length_stats) != {"0", "1"}:
        errors.append({"kind": "both_classes_required"})
    elif max(item["median_words"] for item in length_stats.values()) > 2 * min(item["median_words"] for item in length_stats.values()):
        warnings.append("Evidence length differs strongly by label. Length/style shortcuts can inflate pilot scores; evaluate a length-only baseline and externally collected negatives before thesis-level generalization claims.")
    optional_empty = {key: sum(not (row.get(key) or "").strip() for row in raw_rows)
                      for key in columns if key not in REQUIRED}
    if optional_empty.get("conceptual_source_text", 0):
        warnings.append("conceptual_source_text has empty values but is excluded from all model inputs and required-field checks.")
    # Identical conceptual evidence for opposite labels demonstrates why it is not the target evidence.
    conceptual_groups = defaultdict(set)
    pairs = defaultdict(list)
    for row in rows:
        if row.get("conceptual_source_text", "").strip():
            conceptual_groups[tuple(normalize(row[key]) for key in TRIPLE) + (normalize(row["conceptual_source_text"]),)].add(row["Label"])
        pairs[tuple(normalize(row[key]) for key in TRIPLE) + (normalize(row.get("source_original_triple", "")), normalize(row.get("CQ", "")))].append(row)
    report = {
        "status": "blocked" if errors else "valid_for_pilot_with_caveats",
        "dataset": str(path), "dataset_sha256": digest, "records": len(raw_rows), "columns": columns,
        "selected_columns": {"triple": list(TRIPLE), "evidence": "instance_source_text", "target": "Label"},
        "label_counts": dict(sorted(Counter(str(row["Label"]) for row in rows).items())),
        "required_invalid_row_ids": invalid_ids, "contradictory_input_groups": conflicts,
        "unique_normalized_inputs": len(buckets), "duplicate_input_rows": duplicate_count,
        "original_triple_mismatch_row_ids": original_mismatches,
        "optional_empty_values": optional_empty, "evidence_length_by_label": length_stats,
        "conceptual_input_groups_with_opposite_labels": sum(len(labels) > 1 for labels in conceptual_groups.values()),
        "paired_claim_groups": sum({row["Label"] for row in values} == {0, 1} for values in pairs.values()),
        "warnings": warnings + ["Triples use conceptual types rather than named instance arguments. This pilot learns scope support for the supplied triple, not verification of a specific named-entity assertion. Automated checks do not establish semantic correctness of every label."],
        "errors": errors,
    }
    return rows, report


def load_rows(dataset_path):
    rows, audit = read_and_audit(dataset_path)
    if audit["errors"]:
        raise DatasetValidationError(json.dumps(audit["errors"]))
    return rows, audit["dataset_sha256"]


def build_groups(rows, threshold):
    """Union all related rows transitively; never rely on adjacent pair ordering."""
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        a, b = find(left), find(right)
        parent[max(a, b)] = min(a, b)

    seen, sources = {}, defaultdict(list)
    for index, row in enumerate(rows):
        for key in related_keys(row):
            if key in seen:
                union(index, seen[key])
            else:
                seen[key] = index
        sources[normalize(row["instance_source_text"])].append(index)
    texts = sorted(sources)
    tokens = [set(re.findall(r"\w+", value)) for value in texts]
    near_pairs = []
    for left, right in combinations(range(len(texts)), 2):
        a, b = tokens[left], tokens[right]
        if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < threshold:
            continue
        similarity = len(a & b) / len(a | b)
        if similarity >= threshold:
            union(sources[texts[left]][0], sources[texts[right]][0])
            near_pairs.append({"row_ids": [rows[sources[texts[left]][0]]["row_id"], rows[sources[texts[right]][0]]["row_id"]],
                               "token_jaccard": similarity})
    groups = {row["row_id"]: f"group_{rows[find(index)]['row_id']:04d}" for index, row in enumerate(rows)}
    return groups, near_pairs


def split_rows(rows, groups, config):
    grouped = defaultdict(list)
    for row in rows:
        grouped[groups[row["row_id"]]].append(row)
    if len(grouped) < 3:
        raise DatasetValidationError("Fewer than three independent groups; leakage-safe train/validation/test splits are impossible")
    fractions = [config[f"{name}_fraction"] for name in SPLITS]
    totals = [sum(row["Label"] == label for row in rows) for label in (0, 1)]
    targets = [[fraction * count for count in totals] for fraction in fractions]

    def cost(counts):
        return sum(((counts[split][label] - targets[split][label]) / max(targets[split][label], 1)) ** 2
                   for split in range(3) for label in (0, 1))

    rng = random.Random(config["seed"])
    best_cost, best = float("inf"), None
    keys = sorted(grouped)
    for _ in range(config["split_search_trials"]):
        order = rng.sample(keys, len(keys))
        order.sort(key=lambda key: -len(grouped[key]))
        counts, chosen = [[0, 0] for _ in SPLITS], {}
        for key in order:
            sizes = [sum(row["Label"] == label for row in grouped[key]) for label in (0, 1)]
            scores = []
            for split in range(3):
                proposed = [values[:] for values in counts]
                proposed[split] = [a + b for a, b in zip(proposed[split], sizes)]
                scores.append(cost(proposed))
            selected = min(rng.sample(range(3), 3), key=scores.__getitem__)
            counts[selected] = [a + b for a, b in zip(counts[selected], sizes)]
            chosen[key] = SPLITS[selected]
        if all(min(values) > 0 for values in counts) and cost(counts) < best_cost:
            best_cost, best = cost(counts), chosen
    if best is None:
        raise DatasetValidationError("Could not create three nonempty group-disjoint splits containing both classes")
    return {row["row_id"]: best[groups[row["row_id"]]] for row in rows}


def leakage_check(rows, assignments, groups, near_pairs):
    buckets = defaultdict(set)
    for row in rows:
        for key in related_keys(row):
            buckets[key].add(assignments[row["row_id"]])
        buckets[("component", groups[row["row_id"]])].add(assignments[row["row_id"]])
    violations = Counter(key[0] for key, splits in buckets.items() if len(splits) > 1)
    for pair in near_pairs:
        if len({assignments[index] for index in pair["row_ids"]}) > 1:
            violations["near_duplicate_evidence"] += 1
    if violations:
        raise DatasetValidationError(f"Cross-split leakage found: {dict(violations)}")
    return {"passed": True, "cross_split_violations": dict(violations),
            "checked": ["normalized_triple", "normalized_instance_source_text", "original_fact", "CQ", "transitive_group", "near_duplicate_evidence"]}


def prepare(config, output_dir):
    output_dir = artifact_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, audit = read_and_audit(HERE / config["dataset"])
    write_json(output_dir / "dataset_audit.json", audit)
    if audit["errors"]:
        raise DatasetValidationError(f"Training blocked. See {output_dir / 'dataset_audit.json'}: {audit['errors']}")
    try:
        groups, near_pairs = build_groups(rows, config["near_duplicate_threshold"])
        assignments = split_rows(rows, groups, config)
        leakage = leakage_check(rows, assignments, groups, near_pairs)
    except DatasetValidationError as exc:
        audit["status"] = "blocked"
        audit["errors"].append({"kind": "invalid_group_split", "message": str(exc)})
        write_json(output_dir / "dataset_audit.json", audit)
        raise
    write_json(output_dir / "run_config.json", config)
    fields = ["row_id", "group_id", "split", "Label", *TRIPLE, "instance_source_text", "Theme"]
    manifest = [dict(row_id=row["row_id"], group_id=groups[row["row_id"]], split=assignments[row["row_id"]],
                     **{key: row.get(key, "") for key in fields[3:]}) for row in rows]
    for name, selected in [("splits", manifest)] + [(split, [item for item in manifest if item["split"] == split]) for split in SPLITS]:
        with (output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
    summary = {
        "dataset_sha256": audit["dataset_sha256"], "seed": config["seed"],
        "manifest_sha256": hashlib.sha256((output_dir / "splits.csv").read_bytes()).hexdigest(),
        "strategy": "Seeded search over indivisible connected groups; minimize squared relative class-count deviations from 70/15/15 targets. Never optimize against model/test scores.",
        "fractions_requested": {split: config[f"{split}_fraction"] for split in SPLITS},
        "group_count": len(set(groups.values())), "largest_group_rows": max(Counter(groups.values()).values()),
        "near_duplicate_pairs": near_pairs, "leakage_check": leakage,
        "splits": {split: {"total": sum(item["split"] == split for item in manifest),
                           "fraction": sum(item["split"] == split for item in manifest) / len(rows),
                           "class_0": sum(item["split"] == split and item["Label"] == 0 for item in manifest),
                           "class_1": sum(item["split"] == split and item["Label"] == 1 for item in manifest),
                           "groups": len({item["group_id"] for item in manifest if item["split"] == split}),
                           "themes": dict(sorted(Counter(item["Theme"] for item in manifest if item["split"] == split).items()))}
                   for split in SPLITS},
    }
    write_json(output_dir / "split_summary.json", summary)
    return rows, assignments


def load_saved_splits(config, output_dir):
    output_dir = artifact_path(output_dir)
    if config != json.loads((output_dir / "run_config.json").read_text(encoding="utf-8")):
        raise DatasetValidationError("Use the exact saved run_config.json for evaluation")
    rows, digest = load_rows(HERE / config["dataset"])
    summary = json.loads((output_dir / "split_summary.json").read_text(encoding="utf-8"))
    if digest != summary["dataset_sha256"]:
        raise DatasetValidationError("Dataset changed since the split manifest was saved")
    path = output_dir / "splits.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["manifest_sha256"]:
        raise DatasetValidationError("Saved split manifest changed")
    with path.open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    if len(manifest) != len(rows) or {int(item["row_id"]) for item in manifest} != {row["row_id"] for row in rows}:
        raise DatasetValidationError("Split manifest does not cover each dataset row exactly once")
    groups, near_pairs = build_groups(rows, config["near_duplicate_threshold"])
    assignments = {int(item["row_id"]): item["split"] for item in manifest}
    if assignments != split_rows(rows, groups, config):
        raise DatasetValidationError("Split assignments differ from the seeded group allocation")
    for item in manifest:
        row = rows[int(item["row_id"])]
        if item["group_id"] != groups[row["row_id"]] or any(str(row[key]) != item[key] for key in REQUIRED):
            raise DatasetValidationError("Split manifest inputs, labels, or groups differ from the dataset")
    leakage_check(rows, assignments, groups, near_pairs)
    return rows, assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = artifact_path(args.output_dir)
    if (output_dir / "model").exists() or (output_dir / "training_log.csv").exists():
        parser.error("Choose a fresh output directory to protect an existing training run")
    prepare(config, output_dir)
    print((output_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    print((output_dir / "split_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
