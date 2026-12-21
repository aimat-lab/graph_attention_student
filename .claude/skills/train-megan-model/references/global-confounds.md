# Global confounds and the global baseline

Read this when the dataset is a **single-target regression** and the user might have a *global
confound*: something simple about the whole molecule (its size, its composition) that predicts a large
share of the target by itself. SKILL.md step 1b says when to bring it up.

## The idea

A model trained on such a property spends its capacity on the global part, and its explanations mostly
show that part (large molecules light up because they are large). A **global baseline** takes it out
first. A small regressor predicts the target from a few *named global properties* (`heavy_atoms`,
`molecular_weight`, `count_O`, ...), and MEGAN is trained only on the **residual** `y - baseline(x)`.

- The model still predicts the property itself (baseline + residual), and the checkpoint carries the
  baseline.
- The explanation channels now show what a molecule has **beyond** its global properties:
  channel 0 = *below* what the global properties predict, channel 1 = *above*.
- The point is to make **local patterns** (substructures) easier to find: the evidence is no longer
  spent on "this molecule is big".

The skill has no plain-versus-baseline comparison, so it cannot say that the baseline *helped* on this
dataset. Say what the baseline took out and what the channels mean now, and leave the claim out.

## What counts as a confound, and what does not

A baseline can only use the **registered catalogue** of the Processing class
(`processing.list_global_properties()`, 43 properties for molecules, `visual_graph_datasets >= 0.18`).
The screening script tags each property with a *kind*:

| kind | examples | typical role |
|---|---|---|
| `size` | `heavy_atoms`, `molecular_weight`, `num_bonds` | the classic global confound |
| `composition` | `count_C`, `count_O`, `num_hydrogens`, `count_sp2` | confound when the target is nearly additive over element types (QM9 polarizability) |
| `topology` | `num_rings`, `density`, `diameter`, `num_aromatic_atoms` | sometimes |
| `chemistry` | `crippen_logp`, `crippen_mr`, `tpsa`, `labute_asa`, `num_hbond_*` | **usually not a confound**: they weigh every atom by its chemical environment, i.e. they are sums of local group contributions |

Taking a `chemistry` property out removes exactly the local evidence the explanations are meant to show
(on AqSolDB `crippen_logp` alone explains R2 0.67 of logS, because the structure acts through groups
like it). Use one only if the user wants effects *beyond* it, and say so. The kinds are a heuristic;
the user decides what is a confound.

Examples from this repository: for **solubility** the confound is molecular volume (the McGowan volume
alone explains R2 0.40 of AqSolDB); for **QM9 polarizability** it is composition (element counts,
hydrogens, sp/sp2/sp3 counts, aromatic atoms; an MLP reaches R2 0.94 and the residual is still
learnable from the structure).

Not possible today: a per-row CSV column that cannot be derived from the SMILES (assay, temperature,
batch), and RDKit descriptors that are not in the catalogue (`BertzCT`, `Kappa`, ...). A missing
descriptor is added by declaring a `@global_property` method on a Processing class in
`visual_graph_datasets`. Tell the user that plainly instead of approximating.

## Screening

```bash
source .venv/bin/activate
python .claude/skills/train-megan-model/scripts/screen_confounds.py \
    --csv YOUR.csv --smiles-column smiles --target-column TARGET --out screening.json
```

It reads the CSV like the experiment does, computes the whole catalogue, fits for each property alone
the two regressors a baseline would use (ridge and a small regularised MLP) and reports validation R2.
About 1.5 minutes for 8,600 molecules, at most 4 threads (`--threads`), at most 20,000 molecules
(`--max-rows`). It trains no MEGAN model. On a cluster, run it through Slurm, not on a login node.

Reading the output:

1. **The ranking** (`R2 ridge`, `R2 mlp`). A big gap means a nonlinear relation. A `chemistry`-kind
   property near the top is expected and is *not* a recommendation.
2. **"All properties together"**, with and without the `chemistry` kind: the most the catalogue can
   explain. Under about 0.05 there is no global confound among these candidates; stop and say so.
3. **The greedy path**: size/composition/topology properties added one by one, with cumulative
   cross-validated R2 (selected on the training split only). **Offer the user the prefixes**, not just
   the full set: "`molecular_weight` alone explains 0.34, with `count_O` 0.48, with `count_N` 0.52". A
   baseline is meant to be a simple model of a few global values, and each added property also removes
   a bit of chemistry. The default stops at 3 properties (`--max-set-size`).
4. **The suggestion** (a `BASELINE` dict), fitted through `GlobalBaseline` itself, with its overfitting
   check. Ridge is suggested unless the MLP beats it by more than 0.02 R2.
5. The numbers come from the script's own random split, not the experiment's split: they estimate what
   the baseline will explain, the run reports the real ones.

## Applying it

In the sub-experiment (the template has the section):

```python
BASELINE = {
    'properties': ['molecular_weight', 'count_O'],       # names from the catalogue
    'regressor': 'sklearn.linear_model.Ridge',             # import path
    'regressor_kwargs': {'alpha': 1.0},
}
EXPORT_ONNX = False        # see Limits
```

and, with a baseline, start from the **redesigned explanation objective** instead of the
`IMPORTANCE_OFFSET` sweep. These are the settings of the validated QM9 baseline runs
(`vgd_torch__megan__qm9__baseline.py`); they are in the template as a commented block:

| setting | value | note |
|---|---|---|
| `EXPLANATION_OBJECTIVE` | `'difference_margin'` | on-channel mass must exceed off-channel mass by a margin |
| `DIFFERENCE_MARGIN_SCALE` | `1.0`, then try `2.0`, `4.0` | **does not transfer between datasets**: read `margin_met` (below) |
| `REGRESSION_MARGIN` | `0.1` | |
| `RDT_FACTOR` | `1.0` | do **not** lower it: on QM9 at 0.3 / 0.1 / 0 the share of atoms marked fell from 98% to 86 / 53 / 39% and the explanations broke |
| `RDT_MASK_ONLY`, `RDT_USE_RAW` | `True`, `True` | `RDT_WARMUP = 0.0`, `RDT_RAMP = 0.0`, `RDT_SAMPLES = 1` |
| `POLAR_FACTOR`, `SPREAD_FACTOR` | `0.3`, `0.5` | |
| `FIDELITY_SUBSET_FACTOR`, `FIDELITY_SUBSET_FRACTION`, `OFF_CHANNEL_FACTOR` | `5.0`, `0.15`, `0.5` | |
| `IMPORTANCE_OFFSET`, `FIDELITY_FACTOR` | `1.0`, `0.1` | |

**`margin_met`** is the fraction of graphs that satisfy the margin. It is the last value of the
`margin_met` column in `.../debug/logs/version_0/metrics.csv`. Near 1.0 the margin is slack (raise the
scale); near 0 it is out of reach (lower it). The QM9 values were swept over 1, 2 and 4. The other
validated redesign configurations in this repository differ: `rb_dual_motifs_v2` (regression) used a
margin scale of 4.0, and the mutagenicity configuration (classification) lowered `POLAR_FACTOR` to 0.1
because 0.3 collapsed whole masks. Do not read the table as universal.

The baseline is fitted on the **training split only**. If it overfits (validation residuals clearly
larger than training residuals; the log line `! the baseline probably overfits` and `baseline_fit.json`
`warnings`), use a more regularised regressor, for the MLP a larger `alpha`.

## Reading the run

The diagnostic gets a `baseline` block and judges the **prediction axis on the residual**
(see interpreting-the-report.md). A model can have a total R2 of 0.9 and have learned nothing beyond
its baseline. Also in the archive: `baseline.zip` and `baseline_fit.json`.

- `baseline.on_eval_graphs.residual_share_of_variance` is what is left for the network. If the
  residual R2 is low (the prediction axis WARNs below 0.3), either the leftover is mostly noise or the
  baseline took too much. Try a smaller property set (a shorter prefix).
- The leave-one-out deviations, the fidelity axes and the explanations all refer to the **residual**.
- The explanation channels read as "below / above what the global properties predict". Put that in the
  channel names (`CHANNEL_INFOS`) and in the human report.

## Limits

- **Single-target regression only.** No classification, no several targets, no `MeganEnsemble`.
  If a user raises a confound for a classification dataset, say in one sentence that baselines do not
  support it yet.
- **No ONNX export.** The ONNX graph is the network alone, which predicts only the residual, so
  `export_megan_onnx` (also `Megan.export_onnx` and `megan export`) refuses a model with a baseline with
  an `ExportError`, and a training run with a `BASELINE` skips the export and logs why. Still set
  `EXPORT_ONNX = False` so that the experiment file says it, and tell the user that no browser model
  comes out of a baseline run. If they need the browser export, ask whether to train without the baseline
  instead.
- **Requires `visual_graph_datasets >= 0.18`** (on PyPI since 2026-12-21; `uv pip install -U visual_graph_datasets`). Check with
  `python -c "from visual_graph_datasets.processing.molecules import MoleculeProcessing as P; print(len(P().list_global_properties()))"`;
  an `AttributeError` means the installed version is too old.
- The baseline stores the *names* of the properties and the import path of the Processing class, so
  that class must be importable when the checkpoint is loaded.
