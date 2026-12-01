"""NLI-initialized binary scope classifier with complete evidence coverage."""

import random
import re
from collections import Counter

import runtime  # Configure local caches before importing Transformers.

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput


def seed_everything(seed, cpu_threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(requested="auto"):
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested)


def humanize(value):
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", value.strip())
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return " ".join(value.replace("_", " ").split())


def model_inputs(row):
    evidence = " ".join(row["instance_source_text"].split())
    claim = f"{humanize(row['subject'])} {humanize(row['relation']).lower()} {humanize(row['object'])}."
    if not evidence or any(not row[key].strip() for key in ("subject", "relation", "object")):
        raise ValueError("Evidence and all three triple fields must be nonempty")
    return evidence, claim


def encode_windows(row, tokenizer, max_length, evidence_stride):
    evidence, claim = model_inputs(row)
    # The unwindowed token list may exceed the model limit; it is never fed to
    # the model directly. Suppress the tokenizer's misleading length warning.
    evidence_ids = tokenizer.encode(evidence, add_special_tokens=False, verbose=False)
    claim_ids = tokenizer.encode(claim, add_special_tokens=False, verbose=False)
    capacity = max_length - len(claim_ids) - tokenizer.num_special_tokens_to_add(pair=True)
    if capacity <= 0 or evidence_stride >= capacity:
        raise ValueError("Claim leaves insufficient evidence capacity for the configured length/stride; increase max_length or reduce evidence_stride")
    windows = []
    for start in range(0, len(evidence_ids), capacity - evidence_stride):
        chunk = evidence_ids[start:start + capacity]
        encoded = tokenizer.prepare_for_model(chunk, pair_ids=claim_ids, add_special_tokens=True,
                                               padding=False, truncation=False, return_attention_mask=True)
        windows.append(dict(encoded))
        if start + capacity >= len(evidence_ids):
            break
    if not windows:
        raise ValueError("Evidence produced no tokens")
    return windows


class CriticDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length, evidence_stride):
        self.rows = rows
        self.encodings = [encode_windows(row, tokenizer, max_length, evidence_stride) for row in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return {"windows": self.encodings[index], "labels": self.rows[index].get("Label", -1)}

    def summary(self):
        counts = [len(windows) for windows in self.encodings]
        return {"records": len(counts), "windows": sum(counts), "max_windows_per_record": max(counts),
                "records_with_multiple_windows": sum(count > 1 for count in counts),
                "window_count_distribution": dict(sorted(Counter(counts).items()))}


class WindowCollator:
    """Batch records rather than windows, so long sources get one loss each."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        features, record_ids = [], []
        for index, item in enumerate(items):
            features.extend(item["windows"])
            record_ids.extend([index] * len(item["windows"]))
        batch = dict(self.tokenizer.pad(features, padding=True, return_tensors="pt"))
        batch["record_ids"] = torch.tensor(record_ids, dtype=torch.long)
        if all(item["labels"] >= 0 for item in items):
            batch["labels"] = torch.tensor([item["labels"] for item in items], dtype=torch.long)
        return batch


def binary_record_logits(nli_logits, record_ids, entailment_id):
    """P(supported) = max_windows P(entailment); neutral is unsupported.

    logsumexp merges contradiction and neutral without discarding the pretrained
    NLI head. Taking maximum log odds is equivalent to maximum support probability.
    """
    other_ids = [index for index in range(nli_logits.shape[-1]) if index != entailment_id]
    margins = nli_logits[:, entailment_id].float() - torch.logsumexp(nli_logits[:, other_ids].float(), dim=-1)
    records = int(record_ids.max().item()) + 1
    support = torch.stack([margins[record_ids == index].max() for index in range(records)])
    return torch.stack([torch.zeros_like(support), support], dim=-1)


class ScopingCritic(nn.Module):
    """A two-label interface over a fully fine-tuned three-label NLI model."""

    def __init__(self, backbone, window_batch_size=2):
        super().__init__()
        self.backbone = backbone
        self.window_batch_size = window_batch_size
        labels = {str(value).casefold(): int(key) for key, value in backbone.config.id2label.items()}
        if set(labels) != {"contradiction", "entailment", "neutral"}:
            raise ValueError("Expected an NLI checkpoint with named contradiction/entailment/neutral labels")
        self.entailment_id = labels["entailment"]

    def forward(self, record_ids, labels=None, **inputs):
        window_count = len(record_ids)
        chunks = []
        for start in range(0, window_count, self.window_batch_size):
            window_inputs = {key: value[start:start + self.window_batch_size] for key, value in inputs.items()}
            if self.training and torch.is_grad_enabled() and window_count > self.window_batch_size:
                # Recompute long-record activations during backward, retaining
                # dropout RNG state. Only small input tensors and logits persist.
                chunk = checkpoint(self._window_logits, use_reentrant=False, preserve_rng_state=True, **window_inputs)
            else:
                chunk = self._window_logits(**window_inputs)
            chunks.append(chunk)
        logits = binary_record_logits(torch.cat(chunks), record_ids, self.entailment_id)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)

    def _window_logits(self, **inputs):
        return self.backbone(**inputs).logits

    def save_pretrained(self, path):
        self.backbone.config.scoping_critic = {
            "format_version": 1, "evidence_column": "instance_source_text",
            "claim_format": "camel_case_split_subject_relation_object_v1",
            "binary_labels": {"0": "unsupported", "1": "supported"},
            "binary_reduction": "entailment_vs_logsumexp_contradiction_neutral",
            "window_pooling": "max_support_probability",
            "window_batch_size": self.window_batch_size,
        }
        self.backbone.save_pretrained(path, safe_serialization=True)


def load_pretrained(config, local_files_only=False):
    options = {"revision": config["model_revision"], "local_files_only": local_files_only}
    # Transformers 4.57's Mistral-regex probe also touches non-Mistral tokenizers
    # and can contact the Hub even with local_files_only=True.
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"], fix_mistral_regex=False, **options)
    backbone = AutoModelForSequenceClassification.from_pretrained(config["model_name"], **options)
    if config.get("freeze_embeddings", False):
        backbone.base_model.embeddings.requires_grad_(False)
    if config["max_length"] > backbone.config.max_position_embeddings:
        raise ValueError("max_length exceeds the checkpoint's positional limit")
    return tokenizer, ScopingCritic(backbone, config["window_batch_size"])


def load_trained(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, fix_mistral_regex=False)
    backbone = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    task = getattr(backbone.config, "scoping_critic", {})
    if task.get("format_version") != 1:
        raise ValueError("The saved model is not a supported ScopingCritic checkpoint")
    # Initial pilot checkpoints predate the memory-only window batch option.
    return tokenizer, ScopingCritic(backbone, task.get("window_batch_size", 2))


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    labels, predictions, probabilities = [], [], []
    for batch in loader:
        gold = batch.pop("labels", None)
        inputs = {key: value.to(device) for key, value in batch.items()}
        probs = model(**inputs).logits.softmax(dim=-1)[:, 1].cpu().tolist()
        if gold is not None:
            labels.extend(gold.tolist())
        probabilities.extend(probs)
        predictions.extend(int(probability >= 0.5) for probability in probs)
    return labels, predictions, probabilities
