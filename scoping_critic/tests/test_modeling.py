"""Check binary NLI reduction, gradients, and tail evidence coverage offline."""

import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from modeling import ScopingCritic, binary_record_logits, encode_windows, model_inputs


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False, **kwargs):
        return [int(word[1:]) for word in text.split()] if text.startswith("t100") else [10, 11, 12]

    def num_special_tokens_to_add(self, pair=True):
        return 3

    def prepare_for_model(self, chunk, pair_ids, **kwargs):
        ids = [1, *chunk, 2, *pair_ids, 2]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class ModelingTests(unittest.TestCase):
    def test_window_microbatches_preserve_predictions_and_gradients(self):
        class TinyNLI(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"})
                self.head = torch.nn.Linear(4, 3)

            def forward(self, input_ids):
                return SimpleNamespace(logits=self.head(input_ids))

        backbone = TinyNLI()
        whole = ScopingCritic(backbone, window_batch_size=20)
        inputs = torch.randn(7, 4)
        records, labels = torch.tensor([0, 0, 0, 0, 0, 1, 1]), torch.tensor([1, 0])
        reference = whole(record_ids=records, labels=labels, input_ids=inputs)
        reference.loss.backward()
        gradients = backbone.head.weight.grad.clone()
        backbone.zero_grad(set_to_none=True)
        chunked = ScopingCritic(backbone, window_batch_size=2)
        actual = chunked(record_ids=records, labels=labels, input_ids=inputs)
        actual.loss.backward()
        self.assertTrue(torch.allclose(reference.logits, actual.logits, atol=1e-6))
        self.assertTrue(torch.allclose(gradients, backbone.head.weight.grad, atol=1e-6))

    def test_nli_probabilities_collapse_then_pool_per_record(self):
        logits = torch.log(torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.8, 0.1], [0.6, 0.1, 0.3]]))
        result = binary_record_logits(logits, torch.tensor([0, 0, 1]), entailment_id=1)
        self.assertTrue(torch.allclose(result.softmax(-1)[:, 1], torch.tensor([0.8, 0.1]), atol=1e-6))

    def test_record_level_loss_backpropagates_through_nli_head(self):
        logits = torch.randn(4, 3, requires_grad=True)
        binary = binary_record_logits(logits, torch.tensor([0, 0, 0, 1]), entailment_id=1)
        torch.nn.functional.cross_entropy(binary, torch.tensor([1, 0])).backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_long_evidence_tail_and_claim_are_preserved(self):
        row = dict(subject="Person", relation="isBornIn", object="City",
                   instance_source_text=" ".join(f"t{index}" for index in range(100, 145)))
        windows = encode_windows(row, TinyTokenizer(), max_length=16, evidence_stride=3)
        observed = {token for window in windows for token in window["input_ids"] if token >= 100}
        self.assertEqual(observed, set(range(100, 145)))
        self.assertGreater(len(windows), 1)
        for window in windows:
            self.assertLessEqual(len(window["input_ids"]), 16)
            self.assertEqual(window["input_ids"][-4:], [10, 11, 12, 2])

    def test_invalid_overlap_is_rejected(self):
        row = dict(subject="Person", relation="r", object="City", instance_source_text="t100 t101")
        with self.assertRaises(ValueError):
            encode_windows(row, TinyTokenizer(), max_length=16, evidence_stride=10)

    def test_claim_uses_only_selected_triple_columns(self):
        evidence, claim = model_inputs(dict(subject="FictionalCharacter", relation="hasCatchphrase", object="Phrase",
                                           instance_source_text=" Source\ntext ", CQ="must not enter the model",
                                           source_original_triple="also excluded", conceptual_source_text="excluded"))
        self.assertEqual((evidence, claim), ("Source text", "Fictional Character has catchphrase Phrase."))


if __name__ == "__main__":
    unittest.main()
