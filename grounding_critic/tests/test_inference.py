"""Exercise grounding inference without a trained checkpoint or network calls."""

from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from grounding_critic.inference import GroundingCritic, main, parse_conceptual_model


ROOT = Path(__file__).resolve().parents[2]


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.directory / "model").mkdir()
        (self.directory / "run_config.json").write_text('{"max_length": 192}', encoding="utf-8")
        self.blocks = [
            {"cq": "What color is rosé wine?", "triples": [
                {"subject": "Wine", "predicate": "hasColor", "object": "WineColor"},
                {"subject": "WineColor", "predicate": "subClassOf", "object": "owl:Thing"},
            ]},
            {"cq": "Which color categories exist?", "triples": [
                {"subject": "Wine", "predicate": "hasColor", "object": "WineColor"},
            ]},
            {"cq": "An empty CQ?", "triples": []},
        ]
        self.logits = torch.tensor([[0.0, 2.0], [0.0, -2.0], [0.0, 0.0]])
        self.offset = 0

        def tokenize(questions, triples, **kwargs):
            start = self.offset
            self.offset += len(questions)
            return {"input_ids": torch.arange(start, self.offset).reshape(-1, 1)}

        def forward(input_ids):
            self.assertTrue(torch.is_inference_mode_enabled())
            return SimpleNamespace(logits=self.logits[input_ids[:, 0]])

        self.tokenizer = Mock(side_effect=tokenize)
        self.model = Mock(side_effect=forward)
        self.model.config.num_labels = 2

    def critic(self, threshold=0.5):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer) as tokenizer_loader, \
             patch("transformers.AutoModelForSequenceClassification.from_pretrained", return_value=self.model) as model_loader:
            critic = GroundingCritic(self.directory, batch_size=2, threshold=threshold, device="cpu")
        tokenizer_loader.assert_called_once_with(
            self.directory / "model", fix_mistral_regex=False, local_files_only=True,
        )
        model_loader.assert_called_once_with(self.directory / "model", local_files_only=True)
        self.model.eval.assert_called_once_with()
        return critic

    def test_batch_scores_provenance_and_threshold_boundary(self):
        original = deepcopy(self.blocks)
        annotated = self.critic().annotate(self.blocks)
        triples = [triple for block in annotated for triple in block["triples"]]
        self.assertEqual([triple["grounding_label"] for triple in triples], [1, 0, 1])
        expected = torch.softmax(self.logits, dim=-1)[:, 1].tolist()
        for triple, score in zip(triples, expected):
            self.assertAlmostEqual(triple["grounding_score"], score)
        self.assertEqual(self.tokenizer.call_count, 2)
        questions, text_pairs = self.tokenizer.call_args_list[0].args
        self.assertEqual(questions, [self.blocks[0]["cq"]] * 2)
        self.assertEqual(text_pairs[0], "Subject: Wine Relation: hasColor Object: WineColor")
        self.assertEqual(self.tokenizer.call_args_list[1].args[0], [self.blocks[1]["cq"]])
        self.assertEqual(self.tokenizer.call_args.kwargs, {
            "padding": True, "truncation": True, "max_length": 192, "return_tensors": "pt",
        })
        self.assertEqual(annotated[2], self.blocks[2])
        self.assertEqual(self.blocks, original)

    def test_custom_threshold_keeps_score_as_positive_class_probability(self):
        annotated = self.critic(threshold=0.75).annotate(self.blocks)
        triple = annotated[1]["triples"][0]
        self.assertEqual(triple["grounding_label"], 0)
        self.assertEqual(triple["grounding_score"], 0.5)

    def test_empty_triples_do_not_call_model(self):
        critic = self.critic()
        self.assertEqual(critic.annotate([self.blocks[2]]), [self.blocks[2]])
        self.assertEqual(critic.annotate([]), [])
        self.model.assert_not_called()
        self.tokenizer.assert_not_called()

    def test_invalid_structure_fails_before_inference(self):
        invalid = [None, {}, ["CQ"], [{"cq": " ", "triples": []}],
                   [{"cq": "CQ", "triples": {}}],
                   [{"cq": "CQ", "triples": [{"subject": "Wine", "object": "Color"}]}],
                   "```json\n[]\n```"]
        for content in invalid:
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_conceptual_model(content)

    def test_missing_checkpoint_and_invalid_options(self):
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint directory not found"):
            GroundingCritic(self.directory / "missing")
        for kwargs in ({"threshold": -0.1}, {"threshold": 1.1}, {"threshold": float("nan")},
                       {"batch_size": 0}, {"batch_size": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GroundingCritic(self.directory, **kwargs)

    def test_cli_writes_companion_json_and_preserves_input(self):
        input_path = self.directory / "Wine_conceptual_model.txt"
        original = json.dumps(self.blocks, ensure_ascii=False)
        input_path.write_text(original, encoding="utf-8-sig")
        critic = self.critic()
        with patch("grounding_critic.inference.GroundingCritic", return_value=critic), \
             patch.object(sys, "argv", ["inference.py", str(input_path)]), \
             patch("sys.stdout", new_callable=io.StringIO):
            main()
        output = input_path.with_name("Wine_conceptual_model_grounded.json").read_text(encoding="utf-8")
        annotated = json.loads(output)
        self.assertIn("rosé", output)
        self.assertEqual(annotated[0]["triples"][0]["grounding_label"], 1)
        self.assertEqual(input_path.read_text(encoding="utf-8-sig"), original)

    def load_experiment(self):
        # Isolate generation imports so these checks cannot make API calls.
        api = ModuleType("api_utils")
        api.send_prompt = Mock(side_effect=["elements", json.dumps(self.blocks)])
        ontology = ModuleType("neon_gpt_ontology_generation")
        ontology.ONTOLOGY_CONFIGS = {}
        spec = importlib.util.spec_from_file_location("experiments_under_test", ROOT / "neon-gpt" / "conceptualization_experiments.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"api_utils": api, "neon_gpt_ontology_generation": ontology}):
            spec.loader.exec_module(module)
        return module

    def test_experiment_scores_generated_json_and_saves_it(self):
        experiment = self.load_experiment()
        output_path = self.directory / "outputs" / "Wine_grounded.json"
        critic = self.critic()
        config = {key: "example" for key in (
            "persona", "domain_name", "keywords", "ontology_metrics", "few_shot_entity_extraction",
        )}
        with patch("grounding_critic.inference.GroundingCritic", return_value=critic) as loader, \
             patch("sys.stdout", new_callable=io.StringIO):
            result = experiment.run_experiment(
                "Wine", requirements="requirements", cqs="CQs", config=config,
                grounding_artifacts_dir=self.directory, grounding_output_path=output_path,
            )
        loader.assert_called_once_with(self.directory, threshold=0.5)
        self.assertEqual(result["conceptual_model"], json.dumps(self.blocks))
        self.assertEqual(result["grounded_conceptual_model_path"], str(output_path))
        self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), result["grounded_conceptual_model"])
        self.assertEqual(result["grounded_conceptual_model"][0]["triples"][0]["grounding_label"], 1)

    def test_experiment_can_skip_grounding(self):
        experiment = self.load_experiment()
        config = {key: "example" for key in (
            "persona", "domain_name", "keywords", "ontology_metrics", "few_shot_entity_extraction",
        )}
        with patch("grounding_critic.inference.GroundingCritic") as loader, \
             patch("sys.stdout", new_callable=io.StringIO):
            result = experiment.run_experiment(
                "Wine", requirements="requirements", cqs="CQs", config=config, grounding=False,
            )
        loader.assert_not_called()
        self.assertIsNone(result["grounded_conceptual_model"])


if __name__ == "__main__":
    unittest.main()
