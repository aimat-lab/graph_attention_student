"""
QM9 polarizability: one table of explanation measures for several MEGAN runs on the fixed test set.

    PYTHONPATH=<worktree> python evaluate.py [run ...]

A run is 'n_m4', 'r_m2' ... (n = alpha target, r = residual to the composition baseline, then the margin) or a
path to a results folder. Channel 0 = lowers the target compared with the mean (blue), channel 1 = raises it
(red). For the residual arms the target is alpha minus an MLP of the element counts, so blue / red mean 'less /
more polarizable than the composition predicts'. An atom is shown in a colour when its importance in that channel
is at least 0.5 and not below the other channel's.

Measures
- prediction: R2 and MAE on alpha for every arm (residual arms: baseline plus prediction), R2 on the arm's own
  target; the baseline alone as reference;
- mask size: share of atoms marked, marked atoms per molecule by side, molecules with nothing marked;
- composition dependence: Spearman of each channel's mean importance with the atom count (heavy atoms) and with
  the number of heteroatoms, and the share of atoms marked red by heavy-atom count;
- single atoms (first FIDELITY_MOLECULES molecules): share of marked atoms acting against their colour, share that
  change the prediction by less than SMALL_EFFECT;
- data-driven rules: for each group of GROUPS the effect on the residual alpha (mean residual of the molecules
  with the group minus without, on the molecules of the subsample outside the test set, in Bohr^3), and how the
  model colours the atoms of the group in the test molecules that have it: share blue and share red. A group
  with a clearly positive effect is expected red, a clearly negative one blue (|effect| >= RULE_EFFECT);
- sufficiency: unmarked atoms replaced by random atoms as in the RDT term; mean absolute change of the prediction.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
RESULTS = PATH.parent / 'results'
DATASET = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k')
DATASET_HYB = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k_hyb')   # residual to the hybridisation-level baseline
DATASET_ENV = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k_env')   # residual to the atom-environment baseline
DEFAULT_RUNS = ['n_m4', 'n_m2', 'n_m1', 'r_m4', 'r_m2', 'r_m1']
FIDELITY_MOLECULES = 500
TERM_TAU = 0.2
SMALL_EFFECT = 0.1
DRAWS = 3
RULE_EFFECT = 0.5
GROUPS = {
    'C=C double bond': '[CX3]=[CX3]', 'C#C triple bond': 'C#C', 'nitrile': 'C#N', 'carbonyl C=O': '[CX3]=[OX1]',
    'aromatic atom': '[a]', 'three-membered ring': '[r3]', 'four-membered ring': '[r4]', 'ether / ester O': '[OX2;!H]',
    'hydroxyl O-H': '[OX2H]', 'primary amine N': '[NX3;H2]', 'fluorine': '[F]', 'nitrogen': '[#7]', 'oxygen': '[#8]',
}


def run_folder(run: str) -> pathlib.Path:
    if pathlib.Path(run).exists():
        return pathlib.Path(run)
    # arms trained with the built-in global baseline (vgd_torch__megan__qm9__baseline__*.py)
    if run.startswith('baseline__'):
        return RESULTS / f'vgd_torch__megan__qm9__{run}' / 'debug'
    return RESULTS / f'vgd_torch__megan__qm9__redesign__{run}' / 'debug'


def load_all(dataset: pathlib.Path = DATASET) -> dict:
    test = set(json.load(open(PATH / 'test_indices.json')))
    records = []
    for chunk in sorted(p for p in dataset.iterdir() if p.is_dir() and 'chunk' in p.name):
        for f in sorted(chunk.iterdir()):
            if f.suffix == '.json':
                data = json.load(open(f))
                records.append((int(f.stem), data))
    return {'test': test, 'records': records}


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    # runs named baseline__* were trained on the polarizability itself with the built-in global baseline (BASELINE
    # parameter): the baseline and the residual are those of the model, not labels of the dataset copy.
    base_mode = runs[0].startswith('baseline__')
    assert all(r.startswith('baseline__') == base_mode for r in runs), 'do not mix baseline__* runs with the others'
    # runs named env_* use the dataset with the atom-environment baseline (all runs of one call must belong to one dataset)
    assert len({r.split('_')[0] if r.startswith(('env', 'hyb')) else '' for r in runs}) == 1, 'do not mix env_*, hyb_* and the other runs'
    all_data = load_all(DATASET_ENV if runs[0].startswith('env') else DATASET_HYB if runs[0].startswith('hyb') else DATASET)
    base_all = {}
    if base_mode:
        # The group effects below are measured on the residual to the baseline of the first run. The other runs
        # fit the same baseline (same training molecules and seed), which is checked on the test molecules.
        model0 = Megan.load(str(run_folder(runs[0]) / 'model.ckpt'))
        everything = [{**{k: np.asarray(v) for k, v in d['graph'].items()}, 'graph_repr': d['smiles']} for _, d in all_data['records']]
        base_all = dict(zip([i for i, _ in all_data['records']], model0.baseline.predict(everything)[:, 0]))
    patterns = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}
    train_rows, test_items = [], []
    for index, data in all_data['records']:
        mol = Chem.MolFromSmiles(data['smiles'])
        alpha, residual, baseline = data['graph']['graph_labels']
        if base_mode:
            baseline = float(base_all[index]); residual = alpha - baseline
        has = {k: mol.HasSubstructMatch(p) for k, p in patterns.items()}
        if index in all_data['test']:
            g = data['graph']
            graph = {k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')}
            graph['graph_repr'] = data['smiles']
            assert mol.GetNumAtoms() == len(g['node_indices']), index
            atoms = {k: np.zeros(mol.GetNumAtoms(), dtype=bool) for k in GROUPS}
            for k, p in patterns.items():
                for match in mol.GetSubstructMatches(p):
                    atoms[k][list(match) if k not in ('three-membered ring', 'four-membered ring') else list(match)] = True
            test_items.append({'graph': graph, 'alpha': alpha, 'residual': residual, 'baseline': baseline, 'mol': mol, 'atoms': atoms})
        else:
            train_rows.append({'residual': residual, **has})
    train = pd.DataFrame(train_rows)
    effects = {k: float(train.loc[train[k], 'residual'].mean() - train.loc[~train[k], 'residual'].mean()) for k in GROUPS if train[k].sum() > 50}
    print(f'{len(test_items)} test molecules, {len(train)} others | group effects on the residual alpha (Bohr^3, with minus without):')
    for k, v in effects.items():
        print(f'   {k:22s} {v:+.2f}  (n {int(train[k].sum())})')

    graphs = [t['graph'] for t in test_items]
    alpha = np.array([t['alpha'] for t in test_items]); baseline = np.array([t['baseline'] for t in test_items])
    residual = np.array([t['residual'] for t in test_items])
    heavy = np.array([t['mol'].GetNumAtoms() for t in test_items])
    hetero = np.array([sum(a.GetSymbol() != 'C' for a in t['mol'].GetAtoms()) for t in test_items])
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=np.float32) for g in graphs])

    rows = []
    for run in runs:
        folder = run_folder(run)
        if not (folder / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        model = Megan.load(str(folder / 'model.ckpt'))
        model.eval()
        residual_arm = base_mode or run.startswith(('r', 'env', 'hyb'))
        # With a built-in baseline graph_output is the total and graph_residual the learned part, the explanations
        # and everything below refer to the latter.
        out_key = 'graph_residual' if base_mode else 'graph_output'
        infos = model.forward_graphs(graphs)
        pred = np.array([float(np.asarray(i[out_key]).reshape(-1)[0]) for i in infos])
        if base_mode:
            arm_baseline = np.array([float(np.asarray(i['graph_baseline']).reshape(-1)[0]) for i in infos])
            assert np.abs(arm_baseline - baseline).max() < 0.05, 'the runs were not fitted with the same baseline'
            own = alpha - arm_baseline
        else:
            own = residual if residual_arm else alpha
        imp = [np.asarray(i['node_importance']) for i in infos]
        blue = [(x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1]) for x in imp]
        red = [(x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]) for x in imp]
        n_blue = np.array([b.sum() for b in blue]); n_red = np.array([r.sum() for r in red])
        side_below = pred < float(model.regression_reference)
        alpha_pred = (np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos]) if base_mode
                      else pred + baseline if residual_arm else pred)
        row = {
            'run': run, 'target': 'residual' if residual_arm else 'alpha',
            'settings': f'margin {model.difference_margin_scale:g}, subset fidelity {model.fidelity_subset_factor:g}, off-channel {model.off_channel_factor:g}',
            'r2_alpha': float(1 - ((alpha_pred - alpha) ** 2).sum() / ((alpha - alpha.mean()) ** 2).sum()),
            'mae_alpha': float(np.abs(alpha_pred - alpha).mean()),
            'r2_own_target': float(1 - ((pred - own) ** 2).sum() / ((own - own.mean()) ** 2).sum()),
            'atoms_marked': float(np.mean(np.concatenate([b | r for b, r in zip(blue, red)]))),
            'blue_atoms__below': float(n_blue[side_below].mean()), 'red_atoms__below': float(n_red[side_below].mean()),
            'blue_atoms__above': float(n_blue[~side_below].mean()), 'red_atoms__above': float(n_red[~side_below].mean()),
            'unmarked': float(np.mean(n_blue + n_red == 0)),
            'molecules_two_colours': float(np.mean((n_blue > 0) & (n_red > 0))),
            'rho_heavy_red': float(spearmanr(heavy, [x[:, 1].mean() for x in imp])[0]),
            'rho_heavy_blue': float(spearmanr(heavy, [x[:, 0].mean() for x in imp])[0]),
            'rho_hetero_red': float(spearmanr(hetero, [x[:, 1].mean() for x in imp])[0]),
            'rho_hetero_blue': float(spearmanr(hetero, [x[:, 0].mean() for x in imp])[0]),
            'red_share__small': float(np.mean([r.mean() for r, n in zip(red, heavy) if n <= 7])),
            'red_share__large': float(np.mean([r.mean() for r, n in zip(red, heavy) if n >= 9])),
            'blue_share__small': float(np.mean([b.mean() for b, n in zip(blue, heavy) if n <= 7])),
            'blue_share__large': float(np.mean([b.mean() for b, n in zip(blue, heavy) if n >= 9])),
        }
        if run == runs[0]:
            row['baseline_r2_alpha'] = float(1 - ((baseline - alpha) ** 2).sum() / ((alpha - alpha.mean()) ** 2).sum())

        # ~ data-driven rules
        agree = []
        for k, effect in effects.items():
            sel = [i for i, t in enumerate(test_items) if t['atoms'][k].any()]
            total = sum(t['atoms'][k].sum() for i, t in enumerate(test_items) if i in set(sel))
            b = sum(blue[i][test_items[i]['atoms'][k]].sum() for i in sel) / max(total, 1)
            r = sum(red[i][test_items[i]['atoms'][k]].sum() for i in sel) / max(total, 1)
            row[f'rule {k}: blue'], row[f'rule {k}: red'], row[f'rule {k}: effect'] = float(b), float(r), effect
            if abs(effect) >= RULE_EFFECT:
                agree.append(r if effect > 0 else b)
        row['rules_agreeing_share'] = float(np.mean(agree))

        # ~ single atoms
        sub = slice(0, FIDELITY_MOLECULES)
        specs, copies = [], []
        for g_index, x in enumerate(imp[sub]):
            for atom in range(len(x)):
                for channel in range(2):
                    if x[atom, channel] >= 0.5:
                        specs.append((g_index, atom, channel)); copies.append(graphs[g_index])
        outs, cursor = [], 0
        with torch.no_grad():
            for data in model._loader_from_graphs(copies, batch_size=1024):
                num_graphs = int(data.batch.max()) + 1
                mask = torch.ones((data.x.shape[0], 2))
                for j in range(num_graphs):
                    _, atom, channel = specs[cursor + j]
                    mask[int(data.ptr[j]) + atom, channel] = 0.0
                outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy()[:, 0]); cursor += num_graphs
        deviation = np.array([pred[g] for g, _, _ in specs]) - np.concatenate(outs)
        channel = np.array([c for _, _, c in specs])
        fidelity = np.where(channel == 1, deviation, -deviation)
        row['atoms_against_blue'] = float(np.mean(fidelity[channel == 0] < -TERM_TAU)) if (channel == 0).any() else float('nan')
        row['atoms_against_red'] = float(np.mean(fidelity[channel == 1] < -TERM_TAU)) if (channel == 1).any() else float('nan')
        row['atoms_small_effect'] = float(np.mean(np.abs(deviation) < SMALL_EFFECT))

        # ~ sufficiency
        rng = np.random.default_rng(0); shifts = []
        for _ in range(DRAWS):
            blended = []
            for g, x in zip(graphs, imp):
                m = x.max(axis=1).astype(np.float32)[:, None]
                feats = np.asarray(g['node_attributes'], dtype=np.float32)
                blended.append({**g, 'node_attributes': m * feats + (1 - m) * pool[rng.integers(0, len(pool), size=len(feats))]})
            out = np.array([float(np.asarray(i[out_key]).reshape(-1)[0]) for i in model.forward_graphs(blended)])
            shifts.append(np.abs(out - pred))
        row['sufficiency_shift'] = float(np.mean(shifts))

        if (folder / 'report.json').exists():
            report = json.load(open(folder / 'report.json'))
            row['diagnostic'] = report['overall']['verdict']
            row['explanation_auc'] = report['axes']['explanation_accuracy'].get('mean_auc')
        rows.append(row)
        print(f'evaluated {run}')

    pd.set_option('display.width', 260); pd.set_option('display.max_rows', 300)
    print(pd.DataFrame(rows).set_index('run').T.to_string(float_format=lambda v: f'{v:.3f}'))
    with open(PATH / ('evaluation_baseline.json' if base_mode else 'evaluation.json'), 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
