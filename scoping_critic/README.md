# Scoping critic pilot

This pipeline fine-tunes a binary source-support classifier using only `subject`, `relation`, `object`, `instance_source_text`, and `Label` from `../Datasets/WDV-CQ-HA_scoping_training_500.csv`. `1` means supported by the supplied evidence; `0` means unsupported, including contradiction and insufficient information. The repository uses **Datasets/**, rather than the singular Dataset/ in the request. The input CSV and `grounding_critic/` are never edited.

The structure follows the existing grounding pipeline: `data.py`, `modeling.py`, `train.py`, `evaluate.py`, `predict_one.py`, `config.json`, and an `artifacts/` directory. Download and plotting caches stay in `scoping_critic/.cache/`. Output directories are required to resolve beneath `scoping_critic/`; trained runs cannot be overwritten by training or preparation commands.

## Install and run

Python 3.10+ is required. From the repository root in PowerShell:

```powershell
python -m venv scoping_critic/.venv
scoping_critic/.venv/Scripts/python.exe -m pip install --cache-dir scoping_critic/.cache/pip -r scoping_critic/requirements.txt

# Audit and save splits; standard library only, no model download.
scoping_critic/.venv/Scripts/python.exe scoping_critic/data.py

# Download, train for at most five epochs, select on validation, evaluate test.
scoping_critic/.venv/Scripts/python.exe scoping_critic/train.py

# Re-evaluate the saved checkpoint and exact saved splits, fully offline.
scoping_critic/.venv/Scripts/python.exe scoping_critic/evaluate.py

# Predict one held-out example.
scoping_critic/.venv/Scripts/python.exe scoping_critic/predict_one.py --test-index 0

# Predict a new evidence/triple pair.
scoping_critic/.venv/Scripts/python.exe scoping_critic/predict_one.py --subject Person --relation isNicknamed --object Name --source-text 'Leopold is nicknamed Leo.'

# Offline regression checks, including label conflicts and leakage.
scoping_critic/.venv/Scripts/python.exe -m unittest discover -s scoping_critic/tests -v
```

On Linux/macOS use `scoping_critic/.venv/bin/python`. The scripts also run directly from `scoping_critic/` with the appropriate interpreter. `--device auto` uses CUDA when available, otherwise CPU; `--device cpu` or `--device cuda` overrides it. Install a compatible CUDA-enabled PyTorch build using the [official PyTorch installer](https://pytorch.org/get-started/locally/) for GPU execution. CPU training uses four threads by default. Worker count is zero for reproducibility and Windows compatibility.

Use a new `--output-dir scoping_critic/artifacts_run2` for another run; evaluation and inference accept the same option and load its saved configuration. `train.py --config scoping_critic/config.json` selects another configuration. `train.py --download-only` audits, saves splits and populates the local model cache; `train.py --local-files-only` then prevents network access. No test scores are used to choose preprocessing, model parameters, thresholds, or checkpoints.

### Linux server: capture training and final scores

Transfer the `scoping_critic/` code and `Datasets/WDV-CQ-HA_scoping_training_500.csv`, preserving their relative paths and capitalization. Create a fresh Linux virtual environment; the Windows `.venv/` directories are not portable. The existing `.cache/` and `artifacts/` directories are optional for a new run. Public pretrained weights download automatically unless `--local-files-only` is specified.

From the repository root, using Bash and Python 3.11+:

```bash
python3 -m venv scoping_critic/.venv
source scoping_critic/.venv/bin/activate
python -m pip install --cache-dir scoping_critic/.cache/pip -r scoping_critic/requirements.txt
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

# Use a new directory for each experiment. Run inside tmux or a scheduler job
# if the SSH connection may close before training finishes.
mkdir -p scoping_critic/artifacts_server_01
set -o pipefail
python -u scoping_critic/train.py \
  --device cuda \
  --output-dir scoping_critic/artifacts_server_01 \
  2>&1 | tee scoping_critic/artifacts_server_01/console.log

# Inspect the final held-out scores and per-class report after completion.
cat scoping_critic/artifacts_server_01/run_status.json
cat scoping_critic/artifacts_server_01/test_metrics.json
cat scoping_critic/artifacts_server_01/test_classification_report.txt
```

For an NVIDIA GPU, install a CUDA-enabled PyTorch build using the [official installation selector](https://pytorch.org/get-started/locally/) in the activated environment if the CUDA check is false. `--device cuda` fails explicitly when CUDA is unavailable; replace it with `--device auto` to permit CPU fallback. The supplied default configuration works on either device; `freeze_embeddings: true` still fine-tunes all six transformer layers, the pooler and the NLI head. Preserve this setting for comparable experiments, or record a deliberate change in a separate configuration before starting another run.

`train.py` automatically evaluates the best validation checkpoint on test after training. `training_log.csv` holds epoch-level training loss, validation accuracy and validation macro F1. `best_checkpoint.json` identifies the selected epoch. `test_metrics.json` and `test_classification_report.csv` contain final accuracy, precision, recall and F1 per class and macro average. Predictions, confusion matrix and the length-only baseline are saved in the same directory. Check for `"status": "complete"` in `run_status.json`; a console log alone is not proof of successful evaluation. `set -o pipefail` also makes the Bash pipeline return failure if training fails despite `tee` succeeding.

Re-evaluate the saved checkpoint without retraining:

```bash
python scoping_critic/evaluate.py --device cuda --output-dir scoping_critic/artifacts_server_01
```

## Model and binary formulation

[`cross-encoder/nli-deberta-v3-small`](https://huggingface.co/cross-encoder/nli-deberta-v3-small) is a six-layer DeBERTa-v3-small checkpoint already trained on SNLI and MultiNLI. Its NLI task and compact encoder are suitable starting points for 500 labeled evidence/claim pairs. This is a task-based selection, not a comparison based on this test set. The [checkpoint configuration](https://huggingface.co/cross-encoder/nli-deberta-v3-small/blob/main/config.json) names the three outputs contradiction, entailment and neutral.

All six NLI transformer layers, the pooler, and the NLI head are fine-tuned. The pretrained embedding module is frozen by default (`freeze_embeddings: true`) to reduce optimizer/gradient memory on this CPU machine and preserve its lexical representations with only 500 rows. Parameter counts are recorded in `environment.json`; set the option to false for full-parameter fine-tuning on a larger machine. At each evidence window, supported probability is the NLI entailment probability; unsupported combines contradiction and neutral using `logsumexp`. The two-class logits are `[0, entailment_logit - logsumexp(other_logits)]`. This retains the pretrained head instead of replacing it with a randomly initialized binary head. `ScopingCritic` returns exactly two logits and trains with binary-class cross entropy. The saved Hugging Face backbone retains its three NLI outputs; **load it through `modeling.load_trained` to apply the saved binary mapping and window pooling**. Its `config.json` records this adapter. Do not interpret raw `AutoModelForSequenceClassification` outputs from the model directory as the final binary predictions.

The evidence is sequence one, and a deterministic rendering of the selected triple is sequence two: CamelCase and underscores are split, relation words are lowercased, then subject, relation and object are joined with a final period. For example, `(Person, isNicknamed, Name)` becomes `Person is nicknamed Name.` No competency question, theme, original instance statement, original verbalisation, conceptual source, or label enters either input sequence. Whitespace is collapsed; content is otherwise preserved. This simple rendering avoids inserting externally inferred entity bindings.

The default paired input limit is 256 tokens. The complete claim and special tokens are reserved first; evidence is divided into overlapping windows with 64 evidence tokens of overlap. Every evidence token, including the final paragraph, is covered. Long claims that leave insufficient evidence capacity cause an explicit error rather than silent claim truncation. Each window is paired with the same complete claim. Record support is the maximum window support probability: a supported claim needs one supporting passage. Cross entropy is computed once per record, with gradients flowing through its most supportive window, rather than copying a positive record label onto every irrelevant window. No window cap silently drops evidence. This existential aggregation can overpredict support for a document containing conflicting passages; resolving document-wide contradictions is beyond this pilot. Extremely long documents can require smaller batches due to memory use.

An evidence window is a consecutive slice of `instance_source_text` tokens, not a new CSV record or a retrieved external passage. For example, suppose the claim and special tokens leave space for 240 evidence tokens. The windows cover evidence tokens 1-240, 177-416, 353-592, and so on: neighboring windows repeat 64 tokens so a supporting sentence near a boundary can remain intact. Tokens are model text pieces, not necessarily whole words. The actual evidence capacity varies with claim length. A short source gets one window.

For one triple, the model scores `[window 1, claim]`, `[window 2, claim]`, etc. If hypothetical support probabilities are 0.12, 0.86 and 0.21, the record probability is 0.86 and the binary prediction is supported. These are explanatory values, not measured scores. The record's original `Label` supervises one pooled loss. A positive record must have at least one supportive window; a negative record penalizes the window currently considered most supportive. All windows from a record stay in the same train/validation/test partition.

`window_batch_size: 2` limits simultaneous windows per backbone call, independently of `batch_size`, which counts CSV records. A ten-window record is processed in five calls and still produces one record prediction/loss. During training, when multiple window calls are needed, activation checkpointing recomputes intermediate activations during backpropagation rather than retaining all of them. It preserves dropout RNG state and gradient flow; it trades extra computation for lower memory use. No evidence windows are discarded. The implementation's checkpoint/gradient equivalence is covered by the offline tests.

Training uses AdamW, linear warmup/decay, gradient clipping, fixed seed 42, and effective batches of eight records (one record per batch, eight accumulation steps). Maximum epochs: five. Validation **macro F1** chooses the checkpoint; ties retain the earlier epoch. Two unimproved epochs stop training. Predictions use a fixed probability threshold of 0.5. No test threshold tuning is performed. The model revision is pinned to `fa2804872c3b4bd748f38c0185cc85775361e735`. Package versions, actual device and resolved model revision are recorded in `environment.json`; deterministic operations are requested with warnings for unsupported kernels. Exact equality across hardware/library versions is not guaranteed.

## Dataset audit and interpretation

The initial audit found 500 rows, 250 per class, no missing selected fields, no invalid selected labels, no disagreements between `original_triple` and the selected triple columns, and no opposite labels for identical normalized evidence/triple inputs. Structural checks run before any model download or optimization. A missing field, malformed CSV, conflicting selected input labels, or an impossible valid split blocks training and is recorded in `dataset_audit.json`. These automated checks cannot certify the factual correctness of all human labels.

There are **130 repeated normalized model inputs**, leaving 370 unique inputs. All original rows are retained and grouped together; requested metrics use original row weights. Duplicate-insensitive metrics are saved separately as `test_unique_input_metrics.json`.

The rows contain 250 positive/negative claim groups: selected triples, original instance statements and competency questions match, while instance evidence changes. Conceptual evidence stays identical for many opposite-label inputs (117 such normalized conceptual-input groups) and has four empty cells. It is therefore unsuitable as the evidence for these labels and is excluded completely.

The triple arguments are often **conceptual types**, such as Person and Name, whereas evidence mentions individual people. Results concern the supplied scope claims; they do not demonstrate factual verification of named instance triples. An existential type-level claim can still be supported by another instance in a negative passage, and relations can have temporal or implicit interpretations. Human semantic adjudication remains necessary before treating the dataset as a factual-consistency benchmark.

Evidence length is a substantial confound: negative median **33 words** (range 23–47), positive median **130 words** (range 22–1,447). Negative passages also often explicitly deny the relation, while positives are longer biographical extracts. A decision stump using only evidence word count is fitted **on training rows only** and evaluated alongside the transformer. A high length-baseline score would limit any claim that the model learned factual support. External natural negatives, length-matched evidence, and entity-level claims would be useful follow-up datasets; this pipeline does not rewrite or relabel the supplied CSV.

## Leakage prevention and splits

All 500 rows are assigned once. Normalization uses Unicode NFKC, case folding and collapsed whitespace for grouping, without changing the dataset or model evidence. An undirected connectivity rule joins rows sharing any of:

- the complete normalized subject/relation/object triple;
- the complete normalized instance source text;
- an original fact in either original-instance verbalisation column;
- the same competency question;
- near-duplicate evidence with word-token-set Jaccard similarity at least 0.85.

Connected components are indivisible, so related positive/negative examples stay together even if reordered or connected indirectly. Only the selected instance evidence is subject to shared-source checks; unused conceptual texts do not enter the model or grouping. Themes are reported, not held out wholesale: this evaluates unseen claim/fact/source groups within potentially familiar themes, rather than unseen-domain transfer. The heuristic near-duplicate rule does not guarantee detection of semantic paraphrases without shared metadata.

The fixed seeded search minimizes relative class-count deviations from requested 70/15/15 proportions. The audited pilot allocation has **91 groups**, largest 16 rows, and no near-duplicate source pairs above the configured threshold. It produces **348/76/76** rows (69.6/15.2/15.2%), with 174/174, 38/38 and 38/38 class counts. Entire groups take priority over exact fractions. The held-out test set has ten independent groups, so its effective sample size is much smaller than 76 rows.

`split_summary.json` records actual proportions, labels, themes, group counts and zero cross-split violations. Dataset and manifest SHA-256 fingerprints are checked at evaluation, and the exact seeded allocation, labels, inputs and group assignments are reconstructed and validated. A changed dataset, manifest, configuration or preprocessing specification is rejected.

## Outputs and actual execution

`artifacts/` contains the immutable split manifest `splits.csv`, full `train.csv`, `validation.csv`, `test.csv`, audit and split summaries, and saved `run_config.json`. A completed run also contains:

- `model/`: best backbone weights (`model.safetensors`), tokenizer, binary adapter metadata, and preprocessing configuration;
- `environment.json`, `preprocessing_summary.json`, `best_checkpoint.json`, `run_status.json`;
- `training_log.csv` and `training_log.json` with measured epoch loss, validation scores, timing and learning rate;
- `test_metrics.json` and `.csv`, per-class/macro/weighted classification reports in CSV/text;
- `test_predictions.csv` with row/group IDs, gold/predicted labels, both probabilities, input text, number of windows, and length-baseline prediction;
- confusion matrix in CSV/PNG (rows true, columns predicted; order unsupported, supported);
- unique-input metrics and training-only length-baseline metrics in JSON.

See `artifacts/run_status.json` for execution state and `artifacts/test_metrics.json` for actual measured scores after a completed run. Audit/split artifacts alone are not evidence that training succeeded. No unexecuted or invented model metrics are reported.

The first execution attempt trained all parameters and was stopped before its first completed epoch because CPU execution stalled with substantial memory use. It produced no validation or test scores. `artifacts/interrupted_attempt.json` preserves its settings and environment. The default configuration was then changed to frozen embeddings and one record per batch, and training restarted from the original pretrained checkpoint with the same seed and split assignments. This resource adjustment was made before observing any validation/test performance.

That restarted CPU process continued after a later stop request was denied and completed three epochs. Validation macro F1 was 1.0 at all three epochs; early stopping retained epoch 1. Its held-out test accuracy was **0.907895**, macro precision **0.922222**, macro recall **0.907895**, and macro F1 **0.907107** on 76 rows. The confusion matrix was `[[38, 0], [7, 31]]`. Unsupported precision/recall/F1 were 0.844444/1.0/0.915663; supported precision/recall/F1 were 1.0/0.815789/0.898551. The training-only length baseline achieved 0.828947 accuracy and 0.828204 macro F1, reinforcing the length-confounding caveat.

The completed CPU pilot predates the window microbatch/checkpointing optimization in the current code; its exact settings are preserved in `artifacts/run_config.json`. Its reported scores are measurements from that run, not a claim about an unexecuted server run. Future runs use the current `config.json` and record their own settings and results in their output directory. Validation results concern just ten independent groups, and test results another ten; a perfect validation score does not establish generalization to other datasets.
