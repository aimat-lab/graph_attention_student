"""
TADF (dEST in eV): one table of explanation measures for several MEGAN runs, on the fixed test set.

    PYTHONPATH=<worktree> python evaluate.py [run ...]

A run is a path to a results folder (containing model.ckpt) or the part of an experiment name after
'vgd_torch__megan__tadf__redesign__' in this worktree's results. Channel 0 = lowers the gap compared with the
mean (blue), channel 1 = raises it (red). An atom is shown in a colour when its importance in that channel is at
least 0.5 and not below the other channel's.

There is no atom-level ground truth. Agreed yardstick: literature rules (MEGAN paper, arXiv 2211.13236;
Friederich et al., arXiv 2010.14236; and the twist rule for donor-acceptor emitters):
- donor groups lower the gap: diarylamine nitrogens, carbazole, phenoxazine, phenothiazine, acridan -> blue;
- a substituent ortho to a donor-acceptor bond twists it and lowers the gap -> blue;
- aryl carbonyl groups lower the gap -> blue;
- conjugated bridges (C=C and C#C between aromatic rings) raise the gap -> red.
Reported per rule: the share of its atoms shown blue and red, over the test molecules that contain it.

Further measures
- prediction: R2 and MAE on dEST;
- mask size: share of atoms marked, marked atoms per molecule by side (predicted below / above the mean),
  molecules with nothing marked, by side;
- molecules without a donor (none of the donor patterns): share of their atoms marked, and in which colour;
- direction of single atoms: a marked atom is switched off in its channel's pooling and its term should move
  the prediction in the channel's direction; share acting against it, and share changing it by less than
  SMALL_EFFECT eV ('marks that change nothing on their own'); on the first FIDELITY_MOLECULES test molecules;
- size dependence: Spearman of the mean importance of each channel with the heavy-atom count;
- sufficiency: unmarked atoms replaced by random atoms (blend with the larger raw importance, as in the RDT
  term); mean absolute change of the prediction in eV.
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
DATASET = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/tadf_sub100k')
DEFAULT_RUNS = ['old', 'm4', 'm4_fs', 'm2_fs', 'm1_fs']
TERM_TAU = 0.01
SMALL_EFFECT = 0.005
DRAWS = 3
# the single-atom test runs one forward pass per marked atom, so it uses the first FIDELITY_MOLECULES test molecules
FIDELITY_MOLECULES = 800

DONORS = {
    'diarylamine N': '[NX3;!$(NC=O);!$(N-[SX4])](c)(c)',
    'carbazole': 'c1ccc2c(c1)c1ccccc1n2',
    'phenoxazine': 'c1ccc2c(c1)Oc1ccccc1N2',
    'phenothiazine': 'c1ccc2c(c1)Sc1ccccc1N2',
    'acridan': 'c1ccc2c(c1)[CX4]c1ccccc1N2',
}
RULES = {
    # name: (SMARTS, expected colour, atoms of the match that count; None = all)
    'donor N': ('[#7;X3;!$(NC=O);!$(N-[SX4]);$(*(:c):c),$(*(-c)(-c))]', 'blue', None),
    'carbazole': (DONORS['carbazole'], 'blue', None),
    'phenoxazine / phenothiazine / acridan': ('c1ccc2c(c1)[O,S,CX4]c1ccccc1N2', 'blue', None),
    'ortho substituent at a donor bond': ('[#7;X3;$(*(c)c),$([nX3])]-!@c1c(-[!#1;!$(c);!$([#7])])cccc1', 'blue', [3]),
    'aryl carbonyl': ('c[CX3](=O)c', 'blue', [1, 2]),
    'conjugated bridge': ('[$(c-[CX3]=[CX3]-c),$(c-C#C-c)]', 'red', None),
    'bridge double / triple bond': ('c-[$([CX3]=[CX3]),$(C#C)]~[$([CX3]),$(C)]-c', 'red', [1, 2]),
}


def run_folder(run: str) -> pathlib.Path:
    if pathlib.Path(run).exists():
        return pathlib.Path(run)
    if run.startswith('full__'):
        return RESULTS / f'vgd_torch__megan__tadf__{run}' / 'debug'
    return RESULTS / f'vgd_torch__megan__tadf__redesign__{run}' / 'debug'


def load_test() -> dict:
    indices = json.load(open(PATH / 'test_indices.json'))
    names = {}
    for chunk in DATASET.iterdir():
        if chunk.is_dir() and 'chunk' in chunk.name:
            for f in chunk.iterdir():
                if f.suffix == '.json':
                    names[int(f.stem)] = f
    graphs, targets, mols = [], [], []
    for index in indices:
        data = json.load(open(names[index]))
        g = data['graph']
        mol = Chem.MolFromSmiles(data['smiles'])
        assert mol is not None and mol.GetNumAtoms() == len(g['node_indices']), index
        graphs.append({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')})
        targets.append(float(g['graph_labels'][0]))
        mols.append(mol)
    rule_atoms = {}
    for name, (smarts, _, keep) in RULES.items():
        pattern = Chem.MolFromSmarts(smarts)
        masks = []
        for mol in mols:
            mask = np.zeros(mol.GetNumAtoms(), dtype=bool)
            for match in mol.GetSubstructMatches(pattern):
                mask[[match[k] for k in keep] if keep else list(match)] = True
            masks.append(mask)
        rule_atoms[name] = masks
    donor_patterns = [Chem.MolFromSmarts(s) for s in DONORS.values()]
    has_donor = np.array([any(m.HasSubstructMatch(p) for p in donor_patterns) for m in mols])
    return {'indices': indices, 'graphs': graphs, 'y': np.array(targets), 'mols': mols, 'rules': rule_atoms,
            'has_donor': has_donor}


def predict(model, graphs: list) -> np.ndarray:
    return np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in model.forward_graphs(graphs)])


def single_atom(model, graphs: list, importance: list, base: np.ndarray) -> np.ndarray:
    """Per marked (graph, atom, channel): prediction minus prediction with the atom switched off in the channel."""
    specs, copies = [], []
    for g_index, x in enumerate(importance):
        for atom in range(len(x)):
            for channel in range(2):
                if x[atom, channel] >= 0.5:
                    specs.append((g_index, atom, channel))
                    copies.append(graphs[g_index])
    outs, cursor = [], 0
    with torch.no_grad():
        for data in model._loader_from_graphs(copies, batch_size=1024):
            num_graphs = int(data.batch.max()) + 1
            mask = torch.ones((data.x.shape[0], 2))
            for j in range(num_graphs):
                _, atom, channel = specs[cursor + j]
                mask[int(data.ptr[j]) + atom, channel] = 0.0
            outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy()[:, 0])
            cursor += num_graphs
    out = np.concatenate(outs) if outs else np.zeros(0)
    return np.array(specs), np.array([base[g] for g, _, _ in specs]) - out


def evaluate(run: str, data: dict) -> dict:
    folder = run_folder(run)
    model = Megan.load(str(folder / 'model.ckpt'))
    model.eval()
    graphs, y = data['graphs'], data['y']
    infos = model.forward_graphs(graphs)
    pred = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])
    importance = [np.asarray(i['node_importance']) for i in infos]
    blue = [(x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1]) for x in importance]
    red = [(x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]) for x in importance]
    sizes = np.array([len(x) for x in importance])
    n_blue = np.array([b.sum() for b in blue]); n_red = np.array([r.sum() for r in red])
    below = pred < float(model.regression_reference)

    row = {
        'run': run,
        'settings': f'margin {model.difference_margin_scale:g}, subset fidelity {model.fidelity_subset_factor:g}, '
                    f'off-channel {model.off_channel_factor:g}, objective {model.explanation_objective}',
        'r2': float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'mae': float(np.abs(pred - y).mean()),
        'reference': float(model.regression_reference),
        'atoms_marked': float(np.mean(np.concatenate([b | r for b, r in zip(blue, red)]))),
        'share_marked__below': float(((n_blue + n_red)[below] / sizes[below]).mean()),
        'share_marked__above': float(((n_blue + n_red)[~below] / sizes[~below]).mean()),
        'blue_atoms__below': float(n_blue[below].mean()), 'red_atoms__below': float(n_red[below].mean()),
        'blue_atoms__above': float(n_blue[~below].mean()), 'red_atoms__above': float(n_red[~below].mean()),
        'unmarked__below': float(np.mean((n_blue + n_red)[below] == 0)),
        'unmarked__above': float(np.mean((n_blue + n_red)[~below] == 0)),
        'molecules_two_colours': float(np.mean((n_blue > 0) & (n_red > 0))),
        'both_channels': float(np.mean(np.concatenate([(x[:, 0] >= 0.5) & (x[:, 1] >= 0.5) for x in importance]))),
        'no_donor_share_marked': float(((n_blue + n_red)[~data['has_donor']] / sizes[~data['has_donor']]).mean()),
        'no_donor_red_share': float((n_red[~data['has_donor']] / sizes[~data['has_donor']]).mean()),
        'no_donor_blue_share': float((n_blue[~data['has_donor']] / sizes[~data['has_donor']]).mean()),
        'rho_atoms_mean_red': float(spearmanr(sizes, [x[:, 1].mean() for x in importance])[0]),
        'rho_atoms_mean_blue': float(spearmanr(sizes, [x[:, 0].mean() for x in importance])[0]),
    }
    for name, (_, expected, _) in RULES.items():
        masks = data['rules'][name]
        sel = [g for g, m in enumerate(masks) if m.any()]
        total = sum(masks[g].sum() for g in sel)
        row[f'rule {name}: molecules'] = len(sel)
        row[f'rule {name}: blue'] = float(sum(blue[g][masks[g]].sum() for g in sel) / max(total, 1))
        row[f'rule {name}: red'] = float(sum(red[g][masks[g]].sum() for g in sel) / max(total, 1))
        row[f'rule {name}: expected'] = expected

    specs, deviation = single_atom(model, graphs[:FIDELITY_MOLECULES], importance[:FIDELITY_MOLECULES], pred[:FIDELITY_MOLECULES])
    if len(specs):
        channel = specs[:, 2]
        fidelity = np.where(channel == 1, deviation, -deviation)
        row['atoms_against_blue'] = float(np.mean(fidelity[channel == 0] < -TERM_TAU)) if (channel == 0).any() else float('nan')
        row['atoms_against_red'] = float(np.mean(fidelity[channel == 1] < -TERM_TAU)) if (channel == 1).any() else float('nan')
        row['atoms_small_effect'] = float(np.mean(np.abs(deviation) < SMALL_EFFECT))

    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=np.float32) for g in graphs])
    rng = np.random.default_rng(0)
    shifts = []
    for _ in range(DRAWS):
        blended = []
        for g, x in zip(graphs, importance):
            m = x.max(axis=1).astype(np.float32)[:, None]
            feats = np.asarray(g['node_attributes'], dtype=np.float32)
            blended.append({**g, 'node_attributes': m * feats + (1 - m) * pool[rng.integers(0, len(pool), size=len(feats))]})
        shifts.append(np.abs(predict(model, blended) - pred))
    row['sufficiency_shift_ev'] = float(np.mean(shifts))

    if (folder / 'report.json').exists():
        report = json.load(open(folder / 'report.json'))
        row['diagnostic'] = report['overall']['verdict']
        row['explanation_auc'] = report['axes']['explanation_accuracy'].get('mean_auc')
    return row


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    data = load_test()
    print(f'{len(data["y"])} test molecules | dEST mean {data["y"].mean():.3f} eV | without a donor: {np.mean(~data["has_donor"]):.2f}')
    for name in RULES:
        print(f'  rule {name}: in {sum(m.any() for m in data["rules"][name])} molecules')
    rows = []
    for run in runs:
        if not (run_folder(run) / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        rows.append(evaluate(run, data))
        print(f'evaluated {run}')
    pd.set_option('display.width', 260)
    pd.set_option('display.max_rows', 300)
    print(pd.DataFrame(rows).set_index('run').T.to_string(float_format=lambda v: f'{v:.3f}'))
    with open(PATH / 'evaluation.json', 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
