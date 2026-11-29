"""
Mutagenicity: one table of explanation measures for several MEGAN runs (classification, channel 0 =
non-mutagenic, channel 1 = mutagenic).

    PYTHONPATH=<worktree> python evaluate.py [run ...]

A run is a path to a results folder (containing model.ckpt), 'baseline' for the recipe model that existed
before this test (main checkout, vgd_torch__megan__mutagenicity__rdt_m40), or the part of an experiment name
after 'vgd_torch__megan__mutagenicity__redesign__' in this worktree's results. All runs are scored on the
same test molecules (the baseline's test_indices.json).

There is no ground truth for the explanations of this dataset. Reported are

- prediction: accuracy, macro F1 and ROC AUC on the test molecules;
- size of the masks: share of the atoms marked (importance >= 0.5) in each channel, in both channels, the
  share of molecules without any marked atom and with both colours; separately for molecules predicted
  mutagenic and non-mutagenic the mean number of atoms marked in each colour, the share of the molecule
  marked and the share of molecules without any mark; the share of the mutagenic marks that sit on alert
  atoms; the share of the alert-carrying molecules predicted mutagenic in which at least one alert atom is
  marked mutagenic; and the share of all marked atoms whose removal changes the probability of their class by less
  than SMALL_EFFECT (marks that do not matter on their own);
- direction of whole channels: the share of molecules in which switching a channel off lowers the predicted
  probability of that channel's class. Probabilities are the model's own (mean of the evidential Dirichlet),
  not raw outputs: a raw output far below zero carries no evidence and its changes do not reach the prediction;
- direction of single atoms: a marked atom is switched off in its channel's pooling and the probability of the
  channel's class should fall; reported is the share for which it rises by more than TERM_TAU;
- structural alerts as a proxy: atoms of classical mutagenicity alerts (ALERTS, SMARTS) - how they are
  marked in molecules predicted mutagenic and in molecules predicted non-mutagenic (where the alert pulls
  against the molecule's side), how often other atoms are marked mutagenic, and the AUC with which the net
  importance (mutagenic minus non-mutagenic) ranks alert atoms above the other atoms of the same molecule;
- sufficiency: unmarked atoms are replaced by random atoms as in the RDT term (blend with the larger raw
  importance of the two channels); share of molecules whose predicted class flips and the mean change of the
  predicted probability of the mutagenic class.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from sklearn.metrics import f1_score, roc_auc_score

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
RESULTS = PATH.parent / 'results'
DATASET = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/mutag/000000_chunk_10000')
BASELINE = pathlib.Path('/media/ssd2/Programming/graph_attention_student/graph_attention_student/experiments/results/'
                        'vgd_torch__megan__mutagenicity__rdt_m40/debug')
DEFAULT_RUNS = ['baseline'] + [f'{arm}__rep{i}' for arm in ('base', 'fs5', 'fs5__off05', 'off05') for i in (1, 2, 3)]
TERM_TAU = 0.005
SMALL_EFFECT = 0.002
DRAWS = 5

# classical structural alerts for mutagenicity (after Ashby and Kazius et al.); every matched atom counts
ALERTS = {
    'aromatic nitro': '[$([N+](=O)[O-]),$(N(=O)=O);$(*a)]',
    'nitro oxygens': '[O;$(O=[N+][O-]),$([O-][N+]=O),$(O=N=O);$(O~[N]a)]',
    'aromatic amine': '[NX3;H2,H1;$(Nc);!$(NC=O);!$(NS=O)]',
    'nitroso': '[N;X2]=O',
    'N-nitroso': '[NX3][N;X2]=O',
    'azo': '[c,C][N;X2]=[N;X2][c,C]',
    'epoxide': '[CX4]1[OX2][CX4]1',
    'aziridine': '[CX4]1[NX3][CX4]1',
    'aliphatic halide': '[CX4;!$(C(F)(F)F)][Cl,Br,I]',
    'hydrazine': '[NX3;!$(NC=O)][NX3;!$(NC=O)]',
}
POLYCYCLIC_MIN_RINGS = 3


def run_folder(run: str) -> pathlib.Path:
    if run == 'baseline':
        return BASELINE
    if pathlib.Path(run).exists():
        return pathlib.Path(run)
    return RESULTS / f'vgd_torch__megan__mutagenicity__redesign__{run}' / 'debug'


def alert_atoms(mol) -> np.ndarray:
    """Boolean mask over the atoms of mol: part of a structural alert."""
    mask = np.zeros(mol.GetNumAtoms(), dtype=bool)
    for smarts in ALERTS.values():
        pattern = Chem.MolFromSmarts(smarts)
        for match in mol.GetSubstructMatches(pattern):
            mask[list(match)] = True
    # polycyclic aromatic systems: fused aromatic rings, at least POLYCYCLIC_MIN_RINGS of them
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)]
    systems = []
    for ring in rings:
        merged = [s for s in systems if len(s['atoms'] & ring) >= 2]
        for s in merged:
            systems.remove(s)
        systems.append({'atoms': set(ring).union(*[s['atoms'] for s in merged]), 'rings': 1 + sum(s['rings'] for s in merged)})
    for s in systems:
        if s['rings'] >= POLYCYCLIC_MIN_RINGS:
            mask[list(s['atoms'])] = True
    return mask


def load_test() -> dict:
    indices = json.load(open(BASELINE / 'test_indices.json'))
    graphs, labels, alerts, smiles = [], [], [], []
    for index in indices:
        data = json.load(open(DATASET / f'{index:07d}.json'))
        g = data['graph']
        mol = Chem.MolFromSmiles(data['smiles'])
        assert mol is not None and mol.GetNumAtoms() == len(g['node_indices']), (index, data['smiles'])
        graphs.append({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')})
        labels.append(int(np.argmax(data['target'])))
        alerts.append(alert_atoms(mol))
        smiles.append(data['smiles'])
    return {'indices': indices, 'graphs': graphs, 'labels': np.array(labels), 'alerts': alerts, 'smiles': smiles}


def logits_of(model, graphs: list) -> np.ndarray:
    return np.array([np.asarray(i['graph_output']).reshape(-1) for i in model.forward_graphs(graphs)])


def probabilities(model, output: np.ndarray) -> np.ndarray:
    """The model's own class probabilities for raw outputs of shape (N, 2)."""
    with torch.no_grad():
        return model.class_probabilities(torch.as_tensor(output, dtype=torch.float32)).numpy()


def channel_direction(model, graphs: list, base: np.ndarray) -> list:
    """Share of the molecules in which switching channel c off lowers logit c relative to the other logit."""
    out = []
    for channel in range(2):
        parts = []
        with torch.no_grad():
            for data in model._loader_from_graphs(graphs, batch_size=512):
                mask = torch.ones((data.x.shape[0], 2))
                mask[:, channel] = 0.0
                parts.append(model.forward(data, node_mask=mask)['graph_output'].numpy())
        fidelity = (probabilities(model, base) - probabilities(model, np.concatenate(parts)))[:, channel]
        out.append(float(np.mean(fidelity > 0)))
    return out


def single_atom_direction(model, graphs: list, importance: list, base: np.ndarray) -> dict:
    specs, copies = [], []
    for g_index, x in enumerate(importance):
        for atom in range(len(x)):
            for channel in range(2):
                if x[atom, channel] >= 0.5:
                    specs.append((g_index, atom, channel))
                    copies.append(graphs[g_index])
    if not specs:
        return {'against_0': float('nan'), 'against_1': float('nan'), 'small_effect': float('nan')}
    outs, cursor = [], 0
    with torch.no_grad():
        for data in model._loader_from_graphs(copies, batch_size=1024):
            num_graphs = int(data.batch.max()) + 1
            mask = torch.ones((data.x.shape[0], 2))
            for j in range(num_graphs):
                _, atom, channel = specs[cursor + j]
                mask[int(data.ptr[j]) + atom, channel] = 0.0
            outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy())
            cursor += num_graphs
    out = np.concatenate(outs)
    channel = np.array([c for _, _, c in specs])
    deviation = probabilities(model, np.array([base[g] for g, _, _ in specs])) - probabilities(model, out)
    fidelity = np.where(channel == 1, deviation[:, 1], deviation[:, 0])
    result = {f'against_{c}': float(np.mean(fidelity[channel == c] < -TERM_TAU)) if (channel == c).any() else float('nan')
              for c in range(2)}
    # marked atoms whose removal changes the probability of their class by less than SMALL_EFFECT
    result['small_effect'] = float(np.mean(np.abs(fidelity) < SMALL_EFFECT))
    return result


def evaluate(run: str, data: dict) -> dict:
    folder = run_folder(run)
    model = Megan.load(str(folder / 'model.ckpt'))
    model.eval()
    graphs, labels, alerts = data['graphs'], data['labels'], data['alerts']
    infos = model.forward_graphs(graphs)
    base = np.array([np.asarray(i['graph_output']).reshape(-1) for i in infos])
    importance = [np.asarray(i['node_importance']) for i in infos]
    pred = base.argmax(axis=1)
    prob = probabilities(model, base)[:, 1]              # predicted probability of the mutagenic class

    non = [(x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1]) for x in importance]       # shown as non-mutagenic
    mut = [(x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]) for x in importance]      # shown as mutagenic
    all_x = np.concatenate(importance)
    row = {
        'run': run,
        'settings': f'subset fidelity {model.fidelity_subset_factor:g}, off-channel {model.off_channel_factor:g}, margin {model.difference_margin_scale:g}',
        'accuracy': float(np.mean(pred == labels)),
        'f1_macro': float(f1_score(labels, pred, average='macro')),
        'roc_auc': float(roc_auc_score(labels, prob)),
        'predicted_mutagenic': float(np.mean(pred == 1)),
        'atoms_marked': float(np.mean(all_x.max(axis=1) >= 0.5)),
        'atoms_non_mutagenic': float(np.mean(np.concatenate(non))),
        'atoms_mutagenic': float(np.mean(np.concatenate(mut))),
        'atoms_both_channels': float(np.mean((all_x[:, 0] >= 0.5) & (all_x[:, 1] >= 0.5))),
        'molecules_unmarked': float(np.mean([not (a.any() or b.any()) for a, b in zip(non, mut)])),
        'molecules_unmarked_correct': float(np.mean([not (a.any() or b.any()) for a, b, ok in zip(non, mut, pred == labels) if ok])),
        'molecules_two_colours': float(np.mean([a.any() and b.any() for a, b in zip(non, mut)])),
    }
    # ~ size of the masks by predicted class
    sizes = np.array([len(x) for x in importance])
    n_mut = np.array([m.sum() for m in mut]); n_non = np.array([m.sum() for m in non])
    for c, name in ((1, 'pred_mutagenic'), (0, 'pred_non_mutagenic')):
        sel = pred == c
        row[f'red_atoms__{name}'] = float(n_mut[sel].mean())
        row[f'blue_atoms__{name}'] = float(n_non[sel].mean())
        row[f'share_marked__{name}'] = float(((n_mut + n_non)[sel] / sizes[sel]).mean())
        row[f'unmarked__{name}'] = float(np.mean((n_mut + n_non)[sel] == 0))
    row['red_marks_on_alert'] = float(np.concatenate(alerts)[np.concatenate(mut)].mean()) if np.concatenate(mut).any() else float('nan')
    # molecules predicted mutagenic that carry an alert: is at least one alert atom marked mutagenic?
    hits = [bool(mut[g][alerts[g]].any()) for g in range(len(alerts)) if pred[g] == 1 and alerts[g].any()]
    row['alert_hit__pred_mutagenic'] = float(np.mean(hits))
    row['red_atoms_when_marked__pred_mutagenic'] = float(n_mut[(pred == 1) & (n_mut > 0)].mean())
    direction = channel_direction(model, graphs, base)
    row['channel_direction_non_mutagenic'], row['channel_direction_mutagenic'] = direction
    row.update({f'atoms_{k}': v for k, v in single_atom_direction(model, graphs, importance, base).items()})

    # ~ structural alerts
    def shares(molecule_selector) -> dict:
        m = n = u = total = 0
        for g_index, alert in enumerate(alerts):
            if not molecule_selector(g_index) or not alert.any():
                continue
            m += mut[g_index][alert].sum()
            n += non[g_index][alert].sum()
            u += (~mut[g_index] & ~non[g_index])[alert].sum()
            total += alert.sum()
        total = max(int(total), 1)
        return {'mutagenic': m / total, 'non_mutagenic': n / total, 'none': u / total, 'n': total}
    with_side = shares(lambda g: pred[g] == 1)
    against_side = shares(lambda g: pred[g] == 0)
    row.update({'alert_in_pred_mutagenic__mut': with_side['mutagenic'], 'alert_in_pred_mutagenic__non': with_side['non_mutagenic'],
                'alert_in_pred_mutagenic__n': with_side['n'],
                'alert_in_pred_non_mutagenic__mut': against_side['mutagenic'], 'alert_in_pred_non_mutagenic__non': against_side['non_mutagenic'],
                'alert_in_pred_non_mutagenic__none': against_side['none'], 'alert_in_pred_non_mutagenic__n': against_side['n']})
    other = np.concatenate([~a for a in alerts])
    row['other_atoms_mutagenic'] = float(np.concatenate(mut)[other].mean())
    aucs = []
    for x, alert in zip(importance, alerts):
        if alert.any() and (~alert).sum() >= 2:
            aucs.append(roc_auc_score(alert.astype(int), x[:, 1] - x[:, 0]))
    row['alert_within_auc'] = float(np.mean(aucs))
    row['molecules_with_alert'] = float(np.mean([a.any() for a in alerts]))

    # ~ sufficiency
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=np.float32) for g in graphs])
    rng = np.random.default_rng(0)
    flips, shift = [], []
    for _ in range(DRAWS):
        blended = []
        for g, x in zip(graphs, importance):
            m = x.max(axis=1).astype(np.float32)[:, None]
            feats = np.asarray(g['node_attributes'], dtype=np.float32)
            blended.append({**g, 'node_attributes': m * feats + (1 - m) * pool[rng.integers(0, len(pool), size=len(feats))]})
        out = logits_of(model, blended)
        flips.append(np.mean(out.argmax(axis=1) != pred))
        shift.append(np.mean(np.abs(probabilities(model, out)[:, 1] - prob)))
    row['sufficiency_class_flips'] = float(np.mean(flips))
    row['sufficiency_probability_shift'] = float(np.mean(shift))

    if (folder / 'report.json').exists():
        report = json.load(open(folder / 'report.json'))
        row['diagnostic'] = report['overall']['verdict']
        row['diagnostic_fidelity_sign'] = report['axes']['fidelity_sign']['verdict']
        row['explanation_auc'] = report['axes']['explanation_accuracy'].get('mean_auc')
    return row


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    data = load_test()
    labels = data['labels']
    print(f'{len(labels)} test molecules, {labels.mean():.2f} mutagenic; with a structural alert: '
          f'{np.mean([a.any() for a, l in zip(data["alerts"], labels) if l == 1]):.2f} of the mutagenic and '
          f'{np.mean([a.any() for a, l in zip(data["alerts"], labels) if l == 0]):.2f} of the non-mutagenic molecules; '
          f'alert atoms are {np.concatenate(data["alerts"]).mean():.2f} of all atoms')
    rows = []
    for run in runs:
        if not (run_folder(run) / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        rows.append(evaluate(run, data))
        print(f'evaluated {run}')
    pd.set_option('display.width', 260)
    pd.set_option('display.max_rows', 200)
    print(pd.DataFrame(rows).set_index('run').T.to_string(float_format=lambda v: f'{v:.3f}'))
    with open(PATH / 'evaluation.json', 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
