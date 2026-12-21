# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Agent skill: `train-megan-model` — read this first

This repository ships an agent skill at **`.claude/skills/train-megan-model/`** (entry point
`SKILL.md`, with `references/` and a `templates/` sub-experiment). It trains a MEGAN model on a
molecular dataset (a CSV of SMILES + targets), asks whether a global confound (size, composition)
dominates a regression target and offers a quick screening for it, judges the explanations with the
built-in post-training diagnostic, tunes the explanation knobs, and delivers a report plus an ONNX
export for browser use. It holds the working procedure and pitfalls that are written down nowhere else
(the sub-experiment must live in `graph_attention_student/experiments/`; tune against `report.json`,
never `report_test.json`; ...), so do not improvise a training run without it.

How to load it: in Claude Code invoke the `train-megan-model` skill; otherwise read
`.claude/skills/train-megan-model/SKILL.md` directly and follow the files it points to.

**Use it without asking** when the user wants to train MEGAN, build an explainable
(self-explaining) property predictor, get explanations or attributions for a molecular dataset,
run `train_model__megan` on a new CSV, or rerun, tune, re-judge or export such a run.

**Offer it** in one short sentence at the start of your first reply, and then wait, when the
session opens without a concrete task or with a general question about what can be done with this
repository or with the user's data. Do not read the skill until they say yes.

**Stay quiet about it** when the work is on the package itself: editing `megan.py`, layers, the
export, tests, or the research experiments (`vgd_torch__megan*`, `pilot_*`). Training runs inside
that kind of work are not a request to use the skill.

If a user-level skill named `megan-xai` is also installed, prefer the in-repo one: the other is a
copy that can lag behind (it predates the ONNX export and the portable-features default), while
this one matches the code you have checked out. When you change what the skill describes
(`train_model__megan.py`, the diagnostic report, the knobs, the export), update the skill in the
same change.

## Important: Virtual Environment

**Always activate the virtual environment before running any scripts or commands:**
```bash
source .venv/bin/activate
```

## Common Development Commands

### Setup and Installation
```bash
# Install torch first due to dependency requirements
uv pip install torch==2.7.1

# Install package in development mode, with the "export" extra (onnx, onnxruntime,
# onnxscript) that the ONNX export and its tests need
uv pip install -e ".[export]"

# Alternative: Install from PyPI
uv pip install graph_attention_student
```

### Testing
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_util.py

# Using nox (recommended)
nox -s test

# megan.js and ONNX Runtime Web tests (fixtures are generated, not checked in)
python scripts/generate_js_fixtures.py
cd js && npm install && npm test
```

### Building
```bash
# Build package using nox
nox -s build

# Build with poetry directly
uv build
```

### Running Experiments
```bash
# Use the CLI to run experiments
python -m graph_attention_student.cli run <experiment_name>

# Run specific examples
python -m graph_attention_student.cli example -n quickstart
```

## High-Level Architecture

### Core Components

**MEGAN Model (`graph_attention_student.torch.megan`)**
- Multi-Explanation Graph Attention Network implementation
- Provides self-explaining graph neural networks with multiple explanation channels
- Main model class: `Megan` - extends PyTorch Lightning module
- Supports both regression and classification tasks

**Experiment Framework (`graph_attention_student.experiments/`)**
- Built on PyComex microframework for reproducible experiments
- Base experiment: `vgd_torch__megan.py` - core MEGAN training pipeline
- Dataset-specific experiments inherit from base (e.g., `vgd_torch__megan__aqsoldb.py`)
- Experiments are parameterized through global variables at the top of each file

**Visual Graph Datasets Integration**
- Uses VGD format for graph datasets (JSON + PNG per element)
- Located in `graph_attention_student.torch.data`
- Supports various molecular and graph datasets (AqSolDB, Mutagenicity, etc.)

**PyTorch Implementation (`graph_attention_student.torch/`)**
- `layers.py` - Graph attention layers (GAT variants)
- `model.py` - Base model abstractions and mixins
- `megan.py` - MEGAN model implementation with explanation capabilities
- `data.py` - Data loading and preprocessing utilities

**ONNX Export (`graph_attention_student.torch.export/`)**
- `export_megan_onnx` / `Megan.export_onnx` / `megan export` write `model.onnx` plus manifest, featurization contract and fixtures
- `portable_processing.py` - the 38-node-feature processing a browser can reproduce; `train_model__megan.py` trains on it by default
- `megan.js` - the JavaScript runtime every portable export carries (featurizer, batching, `MeganModel.predict`); its tests live in `js/`
- User guide: `ONNX_EXPORT.md`; design: `adr/002-onnx-export.md`, `adr/003-portable-features-by-default.md`, `adr/004-javascript-runtime-in-every-export.md`

### Key Patterns

**Experiment Inheritance**
- Create sub-experiments by extending base experiments
- Override parameters at module level (e.g., `VISUAL_GRAPH_DATASET = 'aqsoldb'`)
- Use `Experiment.extend()` pattern for code reuse

**Model Configuration**
- `UNITS` - Layer structure for graph encoder
- `NUM_CHANNELS` - Number of explanation channels (typically 2 for regression)
- `IMPORTANCE_FACTOR` - Weight for explanation training loss
- `FINAL_UNITS` - Final MLP structure (last value = number of targets)

**Dataset Types**
- Regression: Use `DATASET_TYPE = 'regression'` and `FINAL_ACTIVATION = 'linear'`
- Classification: Use `DATASET_TYPE = 'classification'` and `FINAL_ACTIVATION = 'softmax'`

**Testing Structure**
- Tests in `tests/` directory follow pytest conventions
- Test utilities in `tests/util.py`
- Visual outputs saved to `ARTIFACTS_PATH` for validation

### CLI Usage

The package provides a CLI through `graph_attention_student.cli`:
- Main command: `megan` (defined via ExperimentCLI)
- Examples: Use `example` subcommand to run predefined examples
- Version info available via `--version`