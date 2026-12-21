# AGENTS.md

Instructions for coding agents working in this repository. The development commands,
architecture and conventions are in `CLAUDE.md`; despite its name nothing in it is specific to
one tool, so read it too. Always `source .venv/bin/activate` before running anything.

## Agent skill: `train-megan-model` — read this first

The repository ships an agent skill at **`.claude/skills/train-megan-model/`**. Its entry point
is `SKILL.md`, which points to `references/*.md` and to `templates/train_model__megan__TEMPLATE.py`
(paths in it are relative to the skill folder). Agents that do not load `.claude/skills/`
automatically should open `SKILL.md` and follow it.

It trains a MEGAN model on a molecular dataset (a CSV of SMILES + targets), asks whether a global
confound (size, composition) dominates a regression target and offers a quick screening for it,
judges the explanations with the built-in post-training diagnostic, tunes the explanation knobs, and
delivers a report plus an ONNX export for browser use. It holds the working procedure and pitfalls that are
written down nowhere else, so do not improvise a training run without it.

- **Use it without asking** when the user wants to train MEGAN, build an explainable
  (self-explaining) property predictor, get explanations or attributions for a molecular dataset,
  run `train_model__megan` on a new CSV, or rerun, tune, re-judge or export such a run.
- **Offer it** in one short sentence at the start of your first reply, and then wait, when the
  session opens without a concrete task or with a general question about what can be done with
  this repository or with the user's data. Do not read the skill until they say yes.
- **Stay quiet about it** when the work is on the package itself: editing `megan.py`, layers, the
  export, tests, or the research experiments (`vgd_torch__megan*`, `pilot_*`).

A user-level skill named `megan-xai` may also be installed. Prefer the in-repo one: the other is a
copy that can lag behind, while this one matches the code you have checked out. When you change
what the skill describes (`train_model__megan.py`, the diagnostic report, the knobs, the export),
update the skill in the same change.
