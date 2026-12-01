# Grounding-head training and evaluation

This pipeline fine-tunes `microsoft/deberta-v3-small` as a grounding head. It predicts whether a competency question matches a subject–relation–object triple. The input dataset is `../Datasets/Grounding_Traininig_Dataset.csv`; it is never modified. The model receives the competency question and `Subject: ... Relation: ... Object: ...`. The target is `gold_label` (`0` or `1`). `source` and `theme` are used only for splitting and are not model inputs.

## Run

From `grounding_critic/`, with Python 3.10+:

```powershell
.venv\Scripts\python train.py --output-dir artifacts_grounding
.venv\Scripts\python evaluate.py --output-dir artifacts_grounding
```

## Score NeOn-GPT conceptual models

From the repository root, using the Python environment with this directory's
requirements installed, run:

```bash
python -m grounding_critic.inference neon-gpt/outputs/Formatted_NeonGPT_Output/Wine_conceptual_model.txt
```

This creates `Wine_conceptual_model_grounded.json` beside the input. The `.txt`
extension is supported because the file contains JSON. The default checkpoint is
`grounding_critic/artifacts_grounding/model/`, with its accompanying
`grounding_critic/artifacts_grounding/run_config.json`. These files must be present
on the machine running inference. Loading is local only; it does not download a
base model or retrain the classifier. To use another artifact location:

```bash
python -m grounding_critic.inference neon-gpt/outputs/Formatted_NeonGPT_Output/Wine_conceptual_model.txt --artifacts-dir /path/to/artifacts_grounding --output /path/to/Wine_grounded.json
```

Each triple is paired with its enclosing CQ. `predicate` is mapped to the
training field `relation`, and the classifier receives exactly the training
format: the question paired with `Subject: ... Relation: ... Object: ...`.
Tokenization uses the saved `max_length`. The model loads once and scores batches,
using CUDA if available, otherwise CPU. Optional flags are `--batch-size 8`,
`--device cpu`, and `--threshold 0.5`.

Each triple gains these fields (illustrative values, not Wine model results):

```json
{
  "subject": "Wine",
  "predicate": "hasColor",
  "object": "WineColor",
  "grounding_label": 1,
  "grounding_score": 0.94
}
```

`grounding_score` is always the softmax probability of **class 1 (grounded)**,
including when the label is 0. `grounding_label` is 1 when that score is at least
the threshold, otherwise 0. This is a model prediction, not a gold annotation or
a calibrated guarantee. No triples are removed. CQ text, order, repeated triples
under different CQs, and empty triple arrays are preserved. The classifier was
trained per CQ/triple pair, so no whole-CQ or whole-model label is inferred.

`neon-gpt/conceptualization_experiments.py` now runs this step automatically in
`run_experiment()` after generating the conceptual-model JSON. It saves
`outputs/experiment_conceptual_model_grounded.json`, relative to the working
directory, and returns the enriched list in `result["grounded_conceptual_model"]`
and the saved path in `result["grounded_conceptual_model_path"]`. The existing
`result["conceptual_model"]` string and generated text file retain the raw output.
The checkpoint is checked and loaded before generation starts.

```python
result = run_experiment(
    domain_description=config["domain_description"],
    config=config,
    grounding_artifacts_dir="/path/to/grounding_critic/artifacts_grounding",
    grounding_output_path="outputs/Wine_conceptual_model_grounded.json",
    grounding_threshold=0.5,
)
```

Those grounding arguments are optional. Set `grounding=False` to run generation
without the critic. The generation environment also needs the packages in
`grounding_critic/requirements.txt` when grounding is enabled.

To check input mapping, batching, score/label semantics, JSON preservation,
the file command, and experiment integration without a trained checkpoint:

```bash
python -m unittest discover -s grounding_critic/tests -v
```

## Split protocol

`config.json` retains the requested 70% train, 15% validation, and 15% test proportions. It assigns entire themes separately inside each source, keeps every record, and includes all three sources in every partition. The exact theme allocation is in `theme_splits`.

Themes are indivisible and vary in size, particularly in CQ2Term where there are only six themes. Therefore the actual row counts are the closest available theme-level allocation, rather than exact 70/15/15 in every source. `artifacts_grounding/splits.csv` records every assignment; `artifacts_grounding/split_summary.json` records exact counts, themes, labels, and the SHA-256 of the dataset. Evaluation rejects a changed CSV or a manifest that differs from the configured allocation.

The model uses AdamW with linear warmup and decay, gradient clipping, validation macro F1 for checkpoint selection, and early stopping. Test metrics are generated only after training from the best validation checkpoint.
