---
name: train-megan-model
description: >-
  Train a MEGAN self-explaining graph neural network on a new molecular dataset (a CSV of
  SMILES + target values) and judge whether the resulting explanations are usable. Use when
  asked to train MEGAN, build an explainable molecular property-prediction model, produce
  attribution/explanations for a molecular dataset, or "train a model on this CSV of molecules
  and report the explanations". Covers: writing a pycomex sub-experiment that extends
  train_model__megan.py, smoke-testing then running it, reading the automatic post-training
  diagnostic (report.json + scorecard/examples/fidelity images), tuning the explanation knobs
  when a run fails its self-check, and assembling a human-facing explanation report. Runs also
  export the model to ONNX, for use in a browser or any other non-Python consumer. For regression
  it also checks for global confounds (a size or composition effect that predicts the target by
  itself and swamps the local patterns): it asks the user, offers a quick screening of candidate
  global properties, and can train on the residual of a global baseline.
---

# Train a MEGAN model on a new molecular dataset

MEGAN is a self-explaining GNN: it predicts a molecular property AND produces per-node/edge
importance masks across multiple **explanation channels**. Getting *usable* explanations (not
just a good prediction) needs per-dataset tuning, and individual runs can converge to bad
explanations even when the prediction is fine. This skill drives that end-to-end and uses the
built-in **post-training diagnostic** as an objective self-check. For regression it also asks
whether a **global confound** (size, composition) dominates the target, because taking that out
first is what lets the explanations show local patterns (step 1b).

Always work inside the project venv: `source .venv/bin/activate`.

## The workflow

### 1. Understand and validate the data
- Confirm the CSV path, the SMILES column, the target column(s), and whether the task is
  **regression** (continuous target) or **classification** (discrete integer classes).
- **Sanity-check the CSV before training** — the loader *silently drops* rows with unparseable
  SMILES or blank/non-numeric targets, so validate up front (replace the placeholders):
  ```bash
  python - <<'PY'
  import pandas as pd
  df = pd.read_csv('YOUR.csv')
  print('rows:', len(df))
  t = 'TARGET_COL'
  print('null/blank targets:', df[t].isna().sum())
  print('non-numeric targets:', pd.to_numeric(df[t], errors='coerce').isna().sum())
  print('regression: target min/mean/max:', df[t].min(), df[t].mean(), df[t].max())
  print('classification: class counts:\n', df[t].value_counts())
  PY
  ```
- For **classification**, check the class balance here — a heavily skewed dataset needs the
  oversampling knobs (`CLASS_OVERSAMPLING` / `OVERSAMPLING_FACTORS`; see knobs-and-troubleshooting.md).
- After every run, read the loader's `loaded N, filtered F, skipped S` log line — it goes to the
  experiment log, not obvious stdout, so find it with
  `grep "loaded" .../results/train_model__megan__<dataset>/debug/experiment_out.log`. If `skipped` /
  `filtered` is a non-trivial fraction of the rows, investigate before trusting the model — you may
  be training on a decimated or biased subset.

### 1b. Ask about global confounds (single-target regression only)
A property is often dominated by something simple about the *whole* molecule, its size or its
composition for example. MEGAN then spends its capacity on that, and its explanations show it
instead of local patterns. A **global baseline** takes it out: a small model predicts the target
from a few named global properties, and MEGAN is trained on what is left. The background, the
screening script and the settings are in **`references/global-confounds.md`**: read it before going on.
- **Ask the user, actively, before creating the experiment.** In your own words, along these lines:
  "Is there something simple about whole molecules (size, element composition, ...) that you expect to
  drive this target by itself? If so I can check: a quick screening predicts the target from a few
  global properties alone (about two minutes, no MEGAN training), and if one explains a lot we can
  train MEGAN on what is left, so that the explanation channels show local effects beyond it. Do you
  have a suspect, and shall I run the screening?"
- If they name a suspect, include it in the screening (`--properties`). If they want the screening, run
  `scripts/screen_confounds.py` (usage in the reference). If they decline, go on to step 2 without a baseline.
- Present the result as the reference describes (the ranking, the greedy prefixes, the `chemistry`-kind
  caveat) and let the **user** choose the properties. Only then add `BASELINE` in step 2. A baseline
  changes what the explanation channels mean, so never add one on your own.
- **Autonomous runs** (nobody to answer): still run the screening, train the plain model, and put the
  screening table with a recommendation into the final report. Do not apply a baseline.
- **Skip this step** (no question, no screening) for classification and for several targets: baselines
  do not support them. It also needs `visual_graph_datasets >= 0.18`; if the script says it is too old,
  tell the user and go on without.

### 2. Create the sub-experiment
- Copy `templates/train_model__megan__TEMPLATE.py` into **`graph_attention_student/experiments/`**
  and rename it `train_model__megan__<dataset>.py`.
  - **It MUST live in that directory** — pycomex resolves the base experiment by filename relative
    to the sub-experiment's own folder. A file elsewhere cannot `Experiment.extend('train_model__megan.py')`.
  - The filename (minus `.py`) becomes the experiment namespace and the archive folder name.
- Fill in every `# TODO`: CSV path, columns, `DATASET_TYPE`, `NUM_CHANNELS`, `FINAL_UNITS` last
  value, and `CHANNEL_INFOS` (what each channel *means* for this task). For classification also set
  `NUM_CLASSES`. Leave the explanation knobs at their defaults — tune them only in step 5.
- Start from the default knob values in the template. Do not pre-tune; tune only in response to
  a failed diagnostic (step 5).
- If the user chose a **baseline** (step 1b): fill in the `BASELINE` section of the template, switch on
  its commented redesign block (a baseline run starts from those settings, not from the
  `IMPORTANCE_OFFSET` sweep), set `EXPORT_ONNX = False` (a baseline model has no ONNX export; say so),
  and name the channels "below baseline" / "above baseline" in `CHANNEL_INFOS`.

### 3. Smoke test (always, before the full run)
- Set `__TESTING__ = True` in the file and run it: `python graph_attention_student/experiments/train_model__megan__<dataset>.py`
- The `@experiment.testing` hook drops it to ~3 epochs. This only checks that the CSV loads, the
  columns are right, SMILES parse, and nothing crashes — it will NOT produce good explanations.
- Fix any config/data errors here (cheap) before committing to a full run.

### 4. Full run
- Set `__TESTING__ = False` and run the same command. Training on GPU is strongly preferred.
  - **Environment note:** if training dies with `CUDA error: no kernel image is available`, the
    installed torch build lacks kernels for this GPU. Either install a matching CUDA build of
    torch, or fall back to CPU by prefixing the command with `CUDA_VISIBLE_DEVICES=""`.
- **What to expect:** a full run is `EPOCHS` epochs (a few seconds/epoch on GPU) followed by a
  heavier analysis/evaluation phase. It writes **many auxiliary files** into the archive — the
  diagnostic reports/images (below) plus supporting PDFs. Only `report.json` / `report_test.json`
  and the `scorecard`/`examples`/`fidelity` images matter for judging the run, plus `onnx_export/`
  if the model is to be used outside Python (step 6); ignore the rest. A noisy log is normal.
- Output (including the diagnostic) is written to
  `graph_attention_student/experiments/results/train_model__megan__<dataset>/**debug**/`. The folder
  is literally named `debug` **because the template sets `__DEBUG__ = True`** — keep it that way so
  the `.../debug/report.json` paths in step 5 resolve. (With `__DEBUG__ = False` the archive becomes
  a timestamped folder you'd have to locate.)
- With a baseline the log also has `fitting the global baseline on N training graphs` with its train and
  validation R2; a `!` line below it is an overfitting warning (use a more regularised regressor).

### 5. Read the diagnostic self-check — the key step
The run writes **two** diagnostics into `.../debug/`:
- **`report.json`** (+ `scorecard.png` / `examples.png` / `fidelity.png`) — computed on the
  **validation** set. This is the **tuning gate**: read it to decide if a run is good and to
  compare knob settings across runs.
- **`report_test.json`** (+ `test_*.png`) — computed on the held-out **test** set. This is the
  **final, unbiased** verdict. Quote it once, for your chosen configuration — never tune against it.

Read `.../debug/report.json` and branch on `overall.verdict` (`PASS` / `WARN` / `FAIL`):
- First check `axes.explanation_accuracy.computed`: if `false`, the metric could not be measured (a
  bug, not a random model — see interpreting-the-report.md) → do NOT sweep knobs.
- **PASS** → explanations are usable on validation; confirm on `report_test.json`, then step 6.
- **WARN / FAIL** → read `overall.reasons` + per-axis values, then consult
  **`references/knobs-and-troubleshooting.md`** (see "Deciding whether to rerun" below).
- **With a baseline**, the prediction axis is judged on the *residual*, and `report.json` has a
  `baseline` block (what the baseline alone explains): see "With a baseline" in
  interpreting-the-report.md. A total R2 of 0.9 can hide a model that learned nothing beyond its baseline.

Because coverage is a **visual** judgement, **open the images with the Read tool** (it renders
PNGs): `Read .../debug/scorecard.png` and `.../debug/examples.png` (use the `test_`-prefixed files
for the test set). If `examples.png` is absent, coverage was not visually verifiable — don't pass
the run on coverage grounds alone. Full field-by-field meaning is in
**`references/interpreting-the-report.md`**.

### 6. Deliver
- If the human asked for a report/explanations, assemble a human-facing summary following
  **`references/human-report.md`** (this synthesizes the run's artifacts into what the user
  actually asked for — separate from the fixed diagnostic).
- If a baseline was used, say which global properties were taken out and how much they explain on
  their own (`baseline.on_eval_graphs.r2`), that the channels mean "below / above what they predict",
  and that there is no ONNX export. Do not claim the baseline improved the explanations: the skill
  trains no plain model to compare against.
- Always state the diagnostic verdict plainly (e.g. "explanations passed the self-check" or
  "explanations failed the fidelity-sign check — I'd recommend rerunning with X").
- If the model is meant to run outside Python (a web page, a JavaScript tool, a non-Python
  service), point to `.../debug/onnx_export/`: `model.onnx` plus the `manifest.json`,
  `featurization.json` and `fixtures.json` a consumer needs, and `megan.js`, which predicts
  from SMILES in a web page or in Node. `ONNX_EXPORT.md` in the repository root explains how
  to run it. If the log says `WARNING: the ONNX export failed`, the reason is
  on that line, most often a missing `export` extra (`uv pip install -e ".[export]"`); the run
  can then be exported afterwards by running `megan export` inside `.../debug/`.

## Deciding whether to rerun (remediation philosophy)
The diagnostic **detects and flags**; it does not auto-tune. Keep model selection honest:
- **Tune against `report.json` (validation), never `report_test.json` (test)** — sweeping knobs and
  picking the best *test* report overfits the test set and inflates the final numbers.
- Runs are **deterministic for a fixed `SEED`**, so a change in `report.json` between runs reflects
  the knob you changed, not RNG noise. (For a robustness estimate, rerun with a different `SEED`.)
- On WARN/FAIL: identify the failing axis → knob (`references/knobs-and-troubleshooting.md`). For any
  explanation-quality failure, first **sweep `IMPORTANCE_OFFSET` in 0.2 increments** — keep the sweep
  small (≤ ~5 settings) so you don't overfit even the validation set. (With a baseline, sweep
  `DIFFERENCE_MARGIN_SCALE` over 1, 2, 4 instead and read `margin_met`; see global-confounds.md.)
- Each rerun **overwrites `debug/`**; copy `report.json` (and `scorecard.png`) aside between attempts
  to compare, and keep a small table of `offset → val verdict / mean_auc`.
- Once you pick the best config, do **one** final run and **report `report_test.json`** as the headline.
- If autonomy was implied ("train it and give me a good model"), run this loop within a small budget
  (e.g. 2–3 attempts) then report; if hands-on, report the diagnosis + recommended knob and ask first.
- A run whose **prediction** is good but **explanations** FAIL is common and is exactly what this
  loop exists to catch — do not ship it as "done" without saying the explanations did not pass.

## Key facts to keep straight
- **Regression** → `NUM_CHANNELS = 2` (channel 0 = negative, 1 = positive); `FINAL_UNITS[-1]` = #targets.
- **Classification** → `NUM_CHANNELS` = #classes; `FINAL_UNITS[-1]` = #classes; set `NUM_CLASSES`.
- **`IMPORTANCE_OFFSET` is the primary explanation lever** — sweep it in 0.2 increments as the
  first response to any explanation problem (coverage, low accuracy, weak separation). Baseline
  runs use the redesigned objective instead, whose lever is `DIFFERENCE_MARGIN_SCALE`.
  `REGRESSION_MARGIN` (default 0, raise to 0.1–0.2 in std units) is the secondary lever.
- `REGRESSION_REFERENCE` is **auto-managed** (the model overwrites it with the running target mean
  during training) and is NOT a tuning knob — leave it at the default.
- Sparsity and explanation-accuracy are **antagonists** — pushing masks sparser can drop the
  explanation-accuracy AUC. Aim for "in the right ballpark", not a maximum of either alone.
- A **global baseline** (`BASELINE`) exists for single-target **regression** only, needs
  `visual_graph_datasets >= 0.18`, and rules out the ONNX export. Never apply one without the user's
  say-so; the channels then mean "below / above what the global properties predict".
- Runs train on the **38 browser-portable features** by default (`PORTABLE_FEATURES = True`), so
  that the exported model can run in a browser. On AqSolDB that left R² unchanged and cost a
  little explanation AUC (−0.024). Set it to `False` only when the model will never leave Python;
  it is a choice of feature set, not a fix for a failed diagnostic — tune the knobs first.
