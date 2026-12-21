# Changelog

## 1.8.0 - 2026-12-21

Version 1.7.0 was never published to PyPI. This release includes everything in it (the ONNX export, below) and
everything since.

Global Baseline

A model can now be trained on what is left of the target after a small regressor has explained the part that is
predicted from *named global properties* of the graph, such as its size or composition. The explanation channels
then show what a graph has beyond those properties. Everything is opt-in; without a baseline nothing changes.

- New `graph_attention_student.torch.baseline.GlobalBaseline`: names of global properties (computed by the dataset's
  Processing, `visual_graph_datasets >= 0.18`), a scikit-learn style regressor, `fit(graphs_train, graphs_val)`
  (training graphs only; warns if the validation residuals are clearly larger than the training ones), `predict`,
  `save` and `load`. Stored as `baseline.json` and `regressor.joblib`.
- `Megan(baseline=...)` trains on `y - baseline` (one helper, `_targets`, at the four places that read the labels). The
  prediction methods return the total: `forward_graphs` and `predict_graphs` give the property itself, with
  `graph_baseline` and `graph_residual` alongside and `predict_graphs(residual=True)` for the learned part.
- The baseline is saved as two more files inside the checkpoint zip and restored by `Megan.load`, so a checkpoint
  stays self-contained. Checkpoints without a baseline are unchanged and old ones load as before.
- `data_from_graph`, `data_list_from_graphs`, `SmilesDataset` and `GraphDataLoader` take `baseline=` and attach
  `Data.baseline`.
- The diagnostic report gets a `baseline` block, total and residual metrics side by side, and judges the prediction
  axis on the residual R2. The scorecard shows the key numbers and the fit warnings.
- `vgd_torch__megan.py` and `train_model__megan.py` get a `BASELINE` parameter.
- Not supported yet: `MeganEnsemble` with baselines, classification, several targets.
- A model with a baseline **cannot be exported to ONNX**. The ONNX graph is the trained network, which predicts only
  the residual; the baseline is added outside of it. `export_megan_onnx`, `Megan.export_onnx` and `megan export` now
  raise an `ExportError` that says so, and `train_model__megan.py` skips the export of a run with a `BASELINE` and logs
  why.
- **Changed requirement:** `visual_graph_datasets` `>=0.17.0` becomes `>=0.18.0` (the catalogue of global
  properties), and `scikit-learn` and `joblib` are now direct dependencies.

Explanation Objective: Subset Fidelity and Off-Channel Weight

Two further opt-in terms for the redesigned explanation objective of 1.6.0. Both default to off, so existing
configurations train as before.

- `fidelity_subset_factor` and `fidelity_subset_fraction`. The fidelity loss checks the direction of a channel as a
  whole, and a channel can pass that test while single nodes in it pull the other way (on AqSolDB, switching off one
  node of the positive channel *raised* the prediction for a third of the nodes marked in it). The new term applies
  the fidelity test to random parts of one randomly drawn channel per graph: the subset is switched off, and the
  prediction has to move against the channel's direction. For classification the fidelity of the removed part is the
  fall of the predicted *probability* of the channel's class, not of its raw output: on the raw output the test could
  be met for free by pushing a class into the range where an evidential loss ignores it (on mutagenicity every
  molecule was then predicted mutagenic).
- `off_channel_factor` (default `1.0`, the behaviour of 1.6.0) weights the off-channel exclusivity term of the
  difference-margin objective. Lowering it permits mass in the second channel; it is meant to be combined with the
  subset fidelity term, which assigns the nodes to channels.
- `difference_margin_class_weights` (default `None`, unchanged): one weight per true class for the margin term of
  the classification objective. `0` removes the demand for a mask of fixed size for a class that is the absence of a
  pattern, such as non-mutagenic.
- Wired into the experiments as `FIDELITY_SUBSET_FACTOR`, `FIDELITY_SUBSET_FRACTION` and `OFF_CHANNEL_FACTOR` in
  `vgd_torch__megan.py` and `train_model__megan.py`, and `DIFFERENCE_MARGIN_CLASS_WEIGHTS` in `vgd_torch__megan.py`.
  Checkpoints from before load with the defaults.

Graph-Level Input Features and Regression Split

- `Megan(graph_attr_dim=..., graph_attr_mode=...)` takes optional graph-level input features, for example the
  standardised size of a molecule, read from `graph['graph_attributes']` and attached by `data_list_from_graphs` as
  `Data.graph_attr`. `'concat'` appends them to the input of the final dense layers, `'offset'` adds a separate
  additive network of them to the output. They never pass through the node masks, so they are neither explained nor
  ablated. Default `0`, the original model. Available in `train_model__megan.py` as `GRAPH_ATTR_DIM` and
  `GRAPH_ATTR_MODE`.
- `Megan(regression_split=...)` fixes the value at which regression targets are split into the negative and the
  positive explanation channel (default `None`: each batch's own mean). A float also fixes the regression reference
  at that value instead of the running mean. For a noisy target combine it with `regression_margin`. A parameter of
  the model only; the experiments do not expose it yet.

`train_model__megan.py` Catches Up

- The explanation-objective settings of 1.6.0 (`EXPLANATION_OBJECTIVE`, `DIFFERENCE_MARGIN_SCALE`, `SPREAD_FACTOR`,
  `POLAR_FACTOR`, `RDT_*`) were wired into `vgd_torch__megan.py` only, so setting them in a CSV-based sub-experiment
  silently did nothing. They now reach the model, each with its off value as the default, and the training metrics
  grid (`MeganTrainingMetricsCallback`: margin satisfied, mask scale, empty masks, undecided values) is tracked here too.

Behavior Changes

- `train_model__megan.py`: `DO_CLUSTERING` now defaults to `False`. The end-of-training concept clustering is
  expensive and concept extraction runs afterwards against the saved checkpoint; set it to `True` in a sub-experiment
  that needs it inline.
- The default `batch_size` of `forward_graphs` and `leave_one_out_deviations` is now `256` (was `1_000` and
  `10_000`). The results are identical, but a test split of 10,000 graphs used to be one batch pushed through the
  network `num_channels + 1` times, which got the process killed without a traceback.

Fixes

- The running mean behind `Megan.regression_reference` weighted each batch by `batch_size / n_samples` before the
  count was updated and started the count at one, so the first training step set the reference to `batch_size` times
  the batch mean. On a target whose mean is far from zero the first predictions were off by up to that much, and the
  resulting gradient inflated Adam's second-moment estimate for many steps. The count now starts at zero, so the
  reference is the exact mean of all targets seen so far.

Packaging

- The wheel and the source distribution no longer contain the data and analysis scripts of the explanation studies
  (`experiments/aqsoldb_size`, `tadf_offchannel`, `qm9_offchannel`, `rb_dual_offchannel`, `mutagenicity_offchannel`).
  They are about 20 MB that no library code reads and had made the wheel 18 MB instead of 3 MB. The experiment files
  that refer to them run from a repository checkout only.

Experiments and Agent Files

- New in the repository: the QM9, TADF, AqSolDB-size, mutagenicity and `rb_dual_motifs_v2` studies of the explanation
  objective and of the global baseline, the defog and circuit sub-experiments of `train_model__megan.py`, and
  `torch/megan_sp.py` with its `pilot_megan_select_predict*` experiments, a prototype of a select-then-predict
  variant of MEGAN that is not wired into the training pipelines.
- The `train-megan-model` skill asks about global confounds for regression targets, offers a screening of candidate
  global properties (`scripts/screen_confounds.py`), and can train on the residual of a baseline. `AGENTS.md` and
  `GEMINI.md` point other coding agents at it, next to `CLAUDE.md`.

## 1.7.0 - 2026-10-20

ONNX Export and Browser-Ready Training

Trained models can be exported to ONNX and run without PyTorch: under ONNX Runtime in
Python, in Node, or directly in the browser, where a static page can predict a property
and draw the explanation with no inference server. `ONNX_EXPORT.md` is the guide.

- `megan export`, `Megan.export_onnx` and `export_megan_onnx` write a self-contained
  `model.onnx` together with `manifest.json`, `featurization.json`, `fixtures.json` and
  `megan.js`.
  Every segment reduction lowers to `ScatterND`, avoiding the `ScatterElements` kernel that
  ONNX Runtime Web's WebGPU backend lacks. Verified on the CPU and on the WASM backend;
  WebGPU is untested. Design: ADR-002.
- `megan.js` runs an export in the browser or in Node, with RDKit.js and ONNX Runtime Web:
  `MeganModel.load(folder, { RDKit, ort })`, then `model.predict(smilesList)`, which
  returns each molecule's prediction (probabilities for a classifier) and per-atom
  importances. It is one ES module with no dependencies of its own and holds the
  reference featurizer, with ports of RDKit's conjugation and hybridization perception.
  Every export with a featurization contract carries a copy from the same package
  version, and jsDelivr serves it from each release tag; there is no npm package.
  Design: ADR-004.
- `PortableMoleculeProcessing` is the molecule processing without its five per-atom
  descriptors, which RDKit.js cannot compute: 38 node and 11 edge features. On AqSolDB it
  matched the full set on test R² (-0.009, p = 0.18) at a small cost in explanation AUC
  (-0.024, p = 0.03); the experiments are `vgd_torch__megan__aqsoldb__featureset*.py`.
- **Changed default:** `train_model__megan.py` now trains on the portable feature set
  (`PORTABLE_FEATURES = True`) and exports the saved model into `<archive>/onnx_export`
  (`EXPORT_ONNX = True`). Sub-experiments that set neither train on 38 instead of 45 node
  features, so their models come out slightly different from before; set
  `PORTABLE_FEATURES = False` for the previous behaviour. Design: ADR-003.
- **Changed requirement:** torch moves from `>=2.1.2,<2.5.1` to `>=2.7.1,<2.8`.
- The export needs the new `export` extra (`onnx`, `onnxruntime`, `onnxscript`).
- `Megan.forward` routes its segment reductions through `_segment_max` / `_segment_sum`
  and takes an optional `num_graphs`. The defaults are the previous calls, so outputs are
  unchanged. The `lay_pool` and `lay_pool_edge` modules they replace are removed; they
  had no parameters, so existing checkpoints load as before.
- `train_model.py` applies a new `after_save` hook once the checkpoint and the processing
  module are on disk. It archives as `process.py` the module the processing was actually
  loaded from, which a `load_processing` hook records in `e['_processing_path']`, rather
  than always `PROCESSING_PATH`.

## 1.6.0 - 2026-08-15

Explanation Objective Redesign

The pooled explanation loss sums node importance, which makes it invariant to how
that mass is distributed. A motif can be justified by any sufficient subset of its
nodes, and the sparsity term then prunes the remainder — on the `rb_dual_motifs_v2`
benchmark the green ring vertex settled at 0.0086, *below* the background level,
because a ring is discriminable from its closing edge alone while only the spoke
route pools importance onto that vertex.

Four new opt-in terms on `Megan` address this. **All default to off**, so an
existing configuration reproduces its previous behaviour exactly.

- `explanation_objective='difference_margin'` (default `'pooled_bce'`, the previous
  behaviour) asks the on-channel pooled importance to exceed the off-channel one by
  a margin, instead of asking the on-channel value to be large in absolute terms.
  For regression the margin scales with `|y - mean| / std` via
  `difference_margin_scale`, so graphs sitting near the reference are not forced to
  invent evidence; for classification it is a constant, labels having no gradation.
  Both variants retain the off-channel exclusivity term.
- `rdt_factor` adds RDT fidelity: entries outside the explanation are replaced with
  random draws from the batch and the prediction is required to survive. This is the
  term that defends the nodes the margin no longer needs. `rdt_mask_only` (default
  `True`) freezes the weights for that pass so the gradient reaches only the mask,
  which is what makes it effective rather than just another prediction loss.
  Supporting knobs: `rdt_samples`, `rdt_use_raw`, `rdt_warmup`, `rdt_ramp`.
- `polar_factor` drives mask values toward 0 or 1 through `x(1-x)`.
- `spread_factor` penalises the effective support size `L1^2/L2^2` per graph and
  channel, gated on the channel being alive.

Two flattened, self-contained reference configurations ship with the reasoning for
each value in their docstrings: `vgd_torch__megan__rb_dual_motifs_v2__redesign.py`
(regression) and `vgd_torch__megan__mutagenicity__redesign.py` (classification, with
polarization lowered to 0.1 — at 0.3 whole masks collapsed to nothing).

On `rb_dual_motifs_v2` the combined recipe moves the green ring vertex from 0.0086
to 0.991 in-mask and the ring leaf from 0.637 to 0.994, drops attention on near-miss
decoys from 7–13x background to 0.4x, and raises test R² from 0.947 to 0.96.
Reproduced across two seeds.

Note that `difference_margin_scale` does **not** transfer between datasets: the same
nominal value was satisfied by 6% of graphs on `rb_dual_motifs_v2` and 83% on
`aqsoldb`. Read the new `margin_met` metric rather than assuming a value binds.

Behaviour Change

- `leave_one_out_fix` (new, **default `True`**) computes the importance normalizer
  from the unmasked importances. Previously the per-graph maximum was taken *after*
  the ablation mask was applied, so "removed channel k" was confounded with
  "rescaled channel j" and the deviations were not comparable across channels. This
  changes the output of `leave_one_out_deviations` relative to 1.5.0; set it to
  `False` to reproduce the old numbers exactly.

Training Metrics Grid

- The tracked grid grows from 6x5 to 7x5 with a row that makes the new terms
  observable during training rather than only in the final report: **Redesign
  Losses** (RDT / polarization / spread on shared axes), **Margin Satisfied** (the
  fraction of graphs meeting the difference margin), **Mask Scale** (the per-graph
  raw maximum — masks can be structurally correct and numerically collapsed at the
  same time, in which case recall at threshold 0.1 and at 0.5 differ by an order of
  magnitude), **Empty Masks** per channel (graphs receiving no explanation at all,
  which a mean over all graphs hides), and **Undecided Values** (the fraction in the
  0.1–0.5 band, i.e. whether polarization is doing anything).
- All ten loss terms are now logged to `metrics.csv`.

Fixes

- `export_metadatas_csv` left `value` unbound and raised `UnboundLocalError` when a
  dataset ships neither a `repr` nor a `value` field, as the synthetic color graph
  datasets do.
- `vgd_torch__megan__aqsoldb.py` / `vgd_torch__megan__mutagenicity.py`: define
  `UNIFORMITY_FACTOR` / `UNIFORMITY_T` — pycomex raises `KeyError` rather than
  `AttributeError` for undefined uppercase parameters, so the base experiment's
  lookup could not fall back to a default.

## 1.5.0 - 2026-07-23

Post-Training Diagnostic (Self-Check)

- New `graph_attention_student/torch/evaluation.py`: an agent-facing post-training
  diagnostic that runs a trained MEGAN model on an evaluation set and writes a JSON
  report (raw values + PASS/WARN/FAIL verdict per axis and overall) plus
  `scorecard.png`, `examples.png`, and `fidelity.png`. Scores five axes — `prediction`,
  `explanation_accuracy` (hard-fail gate), `fidelity_sign`, `fidelity_magnitude`,
  `coverage` — plus a `divergence` gate (NaN / exploded loss). The
  `explanation_accuracy` axis reports `computed: false` when the metric cannot be
  measured, so a broken measurement is never mistaken for a random model. Public
  entry points: `generate_diagnostic_report()` and `compute_diagnostics()`.
- Wired into the `evaluate_model` hook of `train_model__megan.py` (validation and
  test) and `vgd_torch__megan.py` (test), each guarded so a diagnostic failure only
  warns rather than crashing the run.
- Added `tests/test_torch_evaluation.py` covering report structure, per-axis verdicts,
  the `computed: false` path, divergence detection, and artifact writing.

Honest Val/Test Evaluation

- Model selection now monitors the validation set instead of the test set, and each
  run emits two reports: `report.json` on validation (the tuning gate) and
  `report_test.json` on test (the final unbiased estimate, with `test_`-prefixed images).
- Determinism: `pl.seed_everything(SEED, workers=True)` in the train hook and fixed
  two unseeded `random.seed()` calls in `train_model.py`, so a fixed `SEED` makes runs
  reproducible and a knob sweep isolates the knob rather than RNG noise.

Explanation Config Round-Trip Fixes

- Persist `importance_mode` and `importance_factor` in `self.hparams` — previously
  never written, so a reloaded model (`Megan.load` / `load_from_checkpoint`) silently
  came back with `importance_mode=None` and `importance_factor=0.0`, breaking post-hoc
  explanation evaluation (`_predict_approximate` skipped its regression→binary
  conversion, degenerating AUC-based metrics).
- Persist the previously-missing `UNIFORMITY_FACTOR` / `UNIFORMITY_T` params in
  `train_model__megan.py` (same latent bug already fixed in `vgd_torch__megan.py`).

Checkpoint / Workflow Fixes

- `model.py`: allowlist Lightning's `AttributeDict` via
  `torch.serialization.add_safe_globals` so `AbstractGraphModel.load` (hence
  `Megan.load`, the quickstart, and evaluation) works under torch ≥ 2.6, which
  defaults `torch.load` to `weights_only=True`.
- `vgd_torch__megan.py`: define `UNIFORMITY_FACTOR` / `UNIFORMITY_T` as real
  parameters — pycomex's `__getattr__` raises `KeyError` so the previous
  `getattr(e, .., default)` default never applied and every sub-experiment lacking
  these params crashed.
- `vgd_torch__megan.py`: guard `torch.cuda.memory_summary()` in `after_experiment`
  with `torch.cuda.is_available()` so a CPU-only run no longer ends "WITH ERROR".

Tooling

- Added the `train-megan-model` Claude Code skill (`.claude/skills/train-megan-model/`):
  drives training a MEGAN model on a new molecular dataset (a CSV of SMILES + target)
  end-to-end — validating the data, writing a pycomex sub-experiment from a template,
  smoke-testing, running, reading the post-training diagnostic self-check, tuning
  explanation knobs on failure (`IMPORTANCE_OFFSET` as the primary lever, swept against
  the validation report), and assembling a human-facing explanation report.

## 1.4.0 - 2026-04-15

Uniformity Regularization

- Added uniformity loss (Wang & Isola, ICML 2020) that encourages graph embeddings to spread
  uniformly on the unit hypersphere per channel, preventing embedding collapse. Uses per-channel
  FIFO queues (shared queue size with MoCo) to measure uniformity over thousands of embeddings.
- New model parameters: `uniformity_factor`, `uniformity_t`.

Training Metrics Dashboard

- Added uniformity loss (`loss_unif`) tracking to `MeganTrainingMetricsCallback`.
- Added embedding uniformity monitoring (mean-vector norm from uniformity queue).
- Replaced "Negative Similarity" plot with "Uniformity" plot in the training dashboard.
- Uniformity loss included in the stacked loss ratio chart.

Documentation

- Fixed the "Python API" example in `README.rst`: added missing `importance_mode='regression'`
  to the `Megan(...)` constructor call, without which `training_step` crashes because
  `training_explanation` never reassigns `loss_expl` from its initial `float`.

Testing

- Added `tests/test_readme_examples.py` covering the README's Python API training and
  load-infer-report snippets end-to-end (scaled-down model and epoch count).
- Added `tests/assets/readme_fixture.csv` (10-row SMILES/target fixture) for those tests.

Housekeeping

- Removed `HISTORY.rst` (superseded by `CHANGELOG.md`).
- Added `release.sh` script automating test → version bump → commit/tag → push →
  GitHub release → build/publish.
- Raised the supported Python floor from 3.8 to 3.9 (`requires-python`, classifiers
  and `noxfile.py` sweep updated to 3.9–3.13); removed the now-unreachable
  `pydyf<0.11.0; python_version<'3.9'` marker and the leftover `poetry-bumpversion`
  dependency from the Poetry era.
- Added `pyarrow>=10.0.0` as a direct dependency so `pl.from_pandas()` handles
  pyarrow-backed pandas string columns (fixes a test failure under newer pandas).
- Introduced a `dev` extra (`nox`, `bump-my-version`, `pytest`) installable via
  `uv pip install -e ".[dev]"`.
- Silenced third-party deprecation noise via `[tool.pytest.ini_options]`
  `filterwarnings` (matplotlib/pyparsing/Pillow, Lightning training UX warnings,
  and Lightning's internal `torch.load` `weights_only` FutureWarning).
- Fixed an invalid `\m` escape in the `negative_log_likelihood` docstring
  (`metrics.py`) by making it a raw string.
- Switched `polars.LazyFrame.collect(streaming=True)` to `collect(engine="streaming")`
  in `torch/data.py` to track the polars 1.25+ API.
- Passed `weights_only=False` explicitly to our own `torch.load` call sites
  (`torch/megan.py`, `torch/model.py`, `tests/test_torch_megan.py`) to silence
  the FutureWarning ahead of PyTorch's default flip.

## 1.3.0 - 2026-03-24

Contrastive Learning

- Replaced SimCLR contrastive loss with MoCo-style queue-based contrastive learning. Uses momentum-updated
  projection heads and per-channel FIFO queues (default 4096) for diverse negative embeddings, decoupling
  the number of negatives from batch size.
- Improved contrastive augmentation strategy: structural edge dropping in non-explained regions, soft
  perturbation of explained regions, and adaptive importance thresholding.
- Reduced from two augmented forward passes to one (single augmented view).
- Added `sim_neg` logging alongside `sim_pos` for monitoring negative similarity.
- Deprecated unused `contrastive_beta` and `contrastive_tau` hard-negative-mining parameters.
- New parameters: `contrastive_queue_size`, `contrastive_momentum`, `contrastive_detach_importance`.

Training Metrics Dashboard

- Added `MeganTrainingMetricsCallback`: generates a 6x5 matplotlib grid each epoch covering loss components,
  loss dynamics, validation quality, explanation quality, gradient health, and hardware utilization.
- Added `batch_metrics` dict to `Megan.training_step` for callback consumption.
- Added ROC-AUC based explanation quality metric (threshold-free separability) with optimal accuracy overlay,
  replacing the fixed-threshold approximation accuracy.

Explanation Loss Improvements

- Fixed median-split bug where samples exactly at the median got incorrect `[False, False]` targets for both
  channels. Now uses a clean `<=` vs `>` partition.
- Restored `regression_margin` support with proper loss masking: samples in the dead zone are excluded from
  the BCE loss entirely rather than receiving wrong targets.
- Switched explanation split from median to mean-based.

Callbacks

- Added `GracefulStopCallback`: first Ctrl+C finishes the current epoch and proceeds to evaluation; second
  Ctrl+C force-quits. Restores original signal handler on teardown.
- Added contrastive warmup scheduling to the base `vgd_torch__megan` experiment via `ContrastiveSchedulerCallback`.

Bugfixes

- Fixed isolated node crash in edge importance pooling: `MaxAggregation` now uses `dim_size=num_nodes` to
  handle graphs with nodes that have no edges.
- Fixed edge_attr/edge_index size mismatch: `forward()` now truncates or pads `edge_attr` to match
  `edge_index` and writes the fix back to `data.edge_attr` for downstream consistency.
- Fixed `training_step` RuntimeError fallback to use `requires_grad=True` so Lightning's backward pass
  doesn't crash on malformed batches.
- Wrapped `training_representation` call in try/except for graceful degradation.
- Fixed projection head double-normalization (removed final BatchNorm before F.normalize).

Experiments & Quality of Life

- Added `vgd_torch__megan__synth2.py` experiment with MoCo contrastive learning enabled.
- Added `e.log_parameters()` at training start to log all experiment parameters.
- Dataset `process.py` is now copied into the experiment archive at training start.
- Increased training example visualizations from 8 to 16.
- Corrected `SPARSITY_FACTOR` comments (removed incorrect "DEPRECATED" label).

## 1.2.0 - 2026-01-22

Data Loading

- Added new random-access data store classes to `torch/data.py` for more efficient data loading:
  - `SmilesStore`: SQLite-backed store for CSV data with random access. Uses thread-local
    connections for multi-worker DataLoader support. Create from CSV via `SmilesStore.from_csv()`.
  - `SmilesGraphStore`: Wraps a `SmilesStore` with a `Processing` instance to convert
    SMILES strings to GraphDict representations on-the-fly.
  - `VisualGraphDatasetStore`: Random-access store for Visual Graph Dataset (VGD) directories.
    Provides direct index-based access (`store[5]` reads `5.json`).
  - `GraphDataLoader`: PyTorch Geometric DataLoader subclass that accepts any `Sequence[GraphDict]`
    and automatically converts to PyG Data objects.
- These new classes provide an alternative to the streaming-based `SmilesDataset` when random
  access is needed (e.g., for validation/test sets or when shuffling is required without reservoir sampling).

## 1.1.0 - 2025-12-02

Command Line Interface

- Fixed a bug where `megan --version` was not working

Experiment Modules

- Added the new experiment module `train_model.py` which is the new base experiment
  that allows for the training of models without a pre-computed visual graph dataset
  and instead uses just a CSV file as the dataset basis.
- Added `train_model__megan.py` which implements the training of a MEGAN model based
  on simple dataset csv files.
- Extended the training scripts to now also track various statistics about the latent
  space of the megan model during the training.

## 1.0.0 - 2025-09-25

Packaging

- Changed the `pyproject.toml` from using poetry to using uv + hatchling now.
- Removed the `torch_scatter` default dependency which should make it possible to install the
  package now with a single pip install operation.
- Added the `weasyprint` dependency for the generation of PDF reports
- Added the `polars` dependency for fast and lazy data frame operations
- bumped the required version for `pycomex` to `0.21.0` as this is the only recent version with backward compatbility to python 3.8
- bumped the required version for `visual_graph_datasets` to `0.17.0` as this is the only recent version with backward compatibility to python 3.8

Functionality

- Changed the default constructor parameters of the `Megan` model.
- Added the `SmilesDataset` class which allows a custom processing based torch Dataset based on
  a CSV / data frame of SMILES strings and target values for easier training. This class implements a
  streaming data loading scheme which makes it possible to handle arbitrarily large datasets with a minimal
  memory footprint.

Documentation

- Added the `00_basic_usage.ipynb` tutorial notebook. Illustrates a basic workflow with model training
  and inference of the trained model.
- Added the `01_full_example.ipynb` tutorial notebook. Illustrates a more involved workflow with train test splitting,
  performance evaluations and manual explanation visualizations.

## 0.18.5 - 2025-05-19

- Added the `torch/_legacy.py` module which contains an older version of the Megan model which needs to
  be supported to enable backwards compatibility for the aggregation prediction model.

## 0.18.4 - 2024-10-16

- Added the `torch/advanced.py` module to contain the advanced functionality that builds on top of the basic
  model functionality.
  - the `explain_value` function directly plots the explanation masks given a domain specific graph representation
    and a model instance.

## 0.18.3 - 2024-10-01

- modified the augementations that are used for the contrastive learning now.
- using the Ruff Linter now
- added the `ruff.toml` configuration file
- removed various unused imports

## 0.18.2 - 2024-08-08

HOTFIX: Removed batchnorm layers in the projection MLPs as this was causing significantly different results when
running the model in eval mode versus in

- modified the GraphAttentionLayerV2 to now use a "look ahead" aggregation of the neighbor nodes as well in the
  message update. significantly improves the explanations for the BA2Motifs dataset.

## 0.18.1 - 2024-08-08

HOTFIX: The `Megan.regression_reference` running mean is now a `nn.Parameter` and therefore also included
when saving/loading the model from persistent files.

## 0.18.0 - 2024-08-08

BACKWARD INCOMPATIBLE CHANGES!

- Completely removed the `kgcnn` and `tensorflow` dependency now as the model is fully ported to torch
  - Remove `graph_attention_student.training` module
  - Remove `graph_attention_student.layers` module
  - Remove `graph_attention_student.data` module
  - Remove `graph_attention_student.models` package
  - Removed all derivations of the `vgd_single.py` experiment modules
- Changes to the model (loading previously exported versions of the model will no longer work!)
  - Using BatchNorm and ELU activation functions in all MLPs now
  - Using BatchNorm and multi layer MLPs for every transformation function in the GraphAttentionLayerV2 now
  - DEPRECATED the `regression_reference` parameter now. On the prediction part of the model this is replaced by
    a running average that calculates the mean of the dataset directly from the batch ground truth labels. For the
    explanation approximation loss, the reference is not locally chosen as the median of the ground truth values in
    each batch.
  - In the calculation of the explanation approximation loss, the model now uses the normalized importances instead
    of the absolute importances. This now prevents the model from cheating the loss by simply decreasing the values
    of the importances further.
  - DEPRECATED the `sparsity_factor` parameter now. Due to the usage of the normalized importances, the sparsity
    can now be more accurately controlled by the `importance_offset` parameter.

Additional changes:

- Updated the examples to be more up-to-date with the current state of the model
- When attempting to load an old model version, there is now an appropriate error message that explains the
  version incompatibility.

## 0.17.0 - 2024-06-28

- Added the `GraphAttentionLayerV2` layer which is an extension of the original `GraphAttentionLayer` layer. The
  new layer now also considers the edge features for the message update and uses MLPs instead of single dense layers.
  These mlps also use batch norm intermediates. This has shown improved convergence speed for almost all datasets.
- Tweaked the value for the importance offset in the "edge" computation of the importance loss so that it produces
  more meaningful results.

## 0.16.3 - 2024-06-07

- Added the new parameter `regression_target` to the default `Megan` class. Possible values are the the string
  literals 'node' and 'edge'. The node-case is the default backwards compatible case where the explanation approximation
  loss is calculated on the basis of the nodes alone. With the new edge-case, the explanation approximation loss is
  based on the edges. Specifically, the edge features as well as the features of the two adjoined nodes. This is a more
  general case as it also considers tasks which are primarily influenced by the edge features and not the node features.

## 0.16.2 - 2024-03-20

- Added the new experiment module `vgd_torch__megan__tadf.py` which trains the MEGAN model on the TADF dataset
  for predicting the singlet-triplet energy gap of molecules.
- The `torch.data.data_from_graph` function now also attaches the `node_coordinates` to the resulting Data object
  as the `data.coords` attribibute - if it exists in the given graph dict.

## 0.16.0 - 2024-03-19

- Added an additional experiment module for training a model on the COMPAS dataset.

MODEL BACKWARDS INCOMPATIBLE

- Made several changes to the torch version of the Megan base model
  - Fixed a crucial bug in the classification implementation of the model, where a softmax operation was applied to the
    classification logits twice which lead to an explosion of the logit values.
  - Implemented the fidelity training loss as a seperate loss term
  - Slightly changed how the explanation approximation loss is computed: Instead of simply summing up the attention values
    themselves. The sum is now computed over learned values based on the initial node features, where the attention values
    are used as weights. This should make it a bit more generic and for example less dependent on the graph / motif size.
  - Added optional labels smoothing for the classification loss to tackle overconfident models
  - Added optional logit normalization for the classification logits to tackle overconfident models

## 0.15.1 - 2024-03-22

. Changed the `vgd_torch.py` base experiment to now define the train test split with a hook because that should be
  more customizable in the future
- Added the `predict_graph` function to the torch model base class which predicts a single graph output to be consistent
  with the tensorflow version

## 0.15.0 - 2024-03-10

- Created a new experiment module `vgd_torch__megan__fia_49k.py` which trains the MEGAN model on the FIA dataset
  for predicting the lewis acidity of molecules.
- Slightly changed the MEGAN model's contrastive learning scheme to now use a projection head before applying the SimCLR
  loss. This is a common practice in the literature and should improve the performance of the model.
- Added the functionality to save the MEGAN model as a PT file to the disk
- Changed the python dependency to allow also newer versions of python

## 0.14.0 - 2024-01-22

The MEGAN pytorch port: The self-explaining Megan graph neural network model has been ported to a pytorch version.
All future developments will likely be done with this pytorch version, due to pytorch's significantly higher
flexibility (it does not need to be compiled into a static graph like tensorflow which enables the use of arbitrary
python during the forward pass and the training step implementation)

- Created a new subpackage `torch` which contains the ported model, custom layer implementations and torch-specific
  data processing utils.
- Created a new set of experiment modules that use the pytorch version of the MEGAN model
  - `vgd_torch.py` the base model that implements the training and evaluation of any `AbstractGraphModel` based model
    without an explenatory aspect
  - `vgd_torch__megan.py` specific implementation for the MEGAN model which includes the explanation specific evaluation
  - `vgd_torch__megan__rb_dual_motifs.py`
  - `vgd_torch__megan__aqsoldb.py`
  - `vgd_torch__megan__mutagenicity.py`

## 0.13.0 - 2023-12-21

- Quality of life improvements to the "vgd_single.py" base experiment. For example it is not possible to inject
  an external list of integer indices to act as the test indices for the experiment. It is also possible to load
  the dataset from the remote file share.
- Changed the base Megan model to now also use dropout layers in the final prediction MLP
- Added the method "predict_graphs_monte_carlo" to the Megan models which can be used to create an uncertainty
  estimation for the model based on the monte-carlo dropout method.

## 0.12.3 - 2023-06-21

- Added the option to return the pooled graph embeddings for a MEGAN model instead of the final prediction and also
  added the method `embedd_graphs` which does this for a list of graph dicts.
- Added the TADF dataset training sub-experiment modules

## 0.12.2 - 2023-05-22

- Added the new method `Megan.leave_one_out_deviations` which is more general

## 0.12.1 - 2023-05-22

- Small fix for the computation of the leave-one-out deviations for the MEGAN model

## 0.12.0 - 2023-05-20

BACKWARDS INCOMPATIBLE - MEGAN update - I changed the basic architecture of the MEGAN model a bit. The
MLP backend is now no longer a concatenation of all the channel-specific graph embeddings. Instead, the
*same* MLP is now used to produce a vector of the final output shape for each of the channels. These
are then added at the end plus a bias weight. This change is motivated by the prior inclusion of the
fidelity training step which turned out to work really well. Conceptionally, it makes more sense to let the
gradients of that fidelity train step affect the MLP as well, but that is only possible with the previously
described changes to the MLP structure so as to not give the model the chance to "cheat" the fidelity.

- Added an experiment which trains the megan model on the "mu" value of the QM9 dataset.

## 0.11.0 - 2023-05-08

MEGAN update - The previously introduced variation `FidelityMegan` turns out not to work great on it's
own, but the developed fidelity train step seems to work very well when integrated into the main megan
model on top of the approximation co-training.

- Added the `train_step_fidelity` method to `Megan` model along with the keyword arguments
  `fidelity_factor` and `fidelity_funcs` to control that behavior.

Fidelity Utils

- Added the module `fidelity` which will contain functions relevant to the computation of fidelity
    - `fidelity.leave_one_out_analysis` can be used to calculate all the leave one out deviations
      for all the pairings of channels and targets.
- Added `visualization.plot_leave_one_out_analysis`
- Added very basic test cases for the above functionality

## 0.10.0 - 2023-05-08

- Added a development version of `FidelityMegan` model which can be trained directly to match a
  fidelity target.
- Added a `keras.load_model` utility function
- Added the `layers.ExplanationGiniRegularization` layer

## 0.9.0 - 2023-05-01

- fixed an important bug with the loading of a previously saved Megan model
- Megan model now implements the `PredictGraphMixin` from `visual_graph_datasets`
- Added the `vgd_counterfactuals` library to the dependencies
- Started to generally move towards the new Functional API of `pycomex`

Examples

- Started working on some actual documented examples
    - `examples/02_saving_models.py`
    - `examples/03_loading_models.py`
    - `examples/04_counterfactuals.py`
- Added `examples/README.rst`

## 0.8.0 - 2023-04-27

- Started moving towards the pycomex functional interface which was introduced in the newest version of
  pycomex
- Changed the pycomex version dependency

## 0.7.2 - 2023-04-27

- Added an alternative explanation co-training parameter to the MEGAN model `regression_weights` which
  will now slowly replace `regression_limits`. The old version will still work but be deprecated in the
  future. This new parameter can be used in junction with `importance_multiplier` to set relative weights
  for negative and positive individually.

## 0.7.1 - 2023-04-01

- Added documentation
- Fixed a bug related to RaggedTensor support in the functions `training.mae` and `training.mse`
- Minor Bug fixes

## 0.7.0 - 2023-03-27

- Moved the contents of `model.py` into individual modules of the `models` package because that module
  was getting way too big.
- Small improvements for the gradient based models and the GNES implementation.
- Changed the version dependency for numpy
- improved the `visualization.plot_regression_map` function

## 0.6.0 - 2023-02-27

- Fixed the classification explanation step in MEGAN
- Added the `keras` model which is important for loading MEGAN models from persistent representation
  on the disk

## 0.5.0 - 2023-01-20

- Added the `templates` folder and some templates to create latex code for the automatic generation
  of tables to represent the experiment results.
- Refactored `examples.vgd_multitask` to `examples.vgd_multitask_megan`: The experiment now utilizes
  the "hook" system of the newest pycomex version. The experiment now does multiple independent experiments
  and the analysis produces a latex table with the mean results for each of the targets.
- Added `examples.vgd_multitask_gnn` as a base experiment which trains a classic GCN model on a multitask
  VGD dataset
- Added `examples.vgd_multitask_gatv2` which trains a GATv2 model on a multitask VGD dataset
- Added `examples.vgd_multitask_gin` which trains a GIN model on a multitask VGD dataset.

## 0.4.0 - 2022-12-19

- Extended `examples.vgd_multitask` to generate more informative artifacts.
- Added function `visualization.plot_regression_fit` which creates a regression plot with the true values
  on the x-axis and the predicted values on the y-axis. But this is not a scatter plot as it was previously
  realized in various experiment scripts. This function will create a heatmap to be more efficient. With
  large amounts of data a scatter plot becomes very memory inefficient when exported as a vector graphic
  PDF!

## 0.3.0 - 2022-12-19

- Added multi-regression explanation support for `Megan`
- Added global graph feature support for `Megan`
- Started to move away from the local implementation of "eye_tracking_dataset" and
  instead replace it's usage with the external package `visual_graph_dataset`.
- Added example `examples.vgd_multitask`
