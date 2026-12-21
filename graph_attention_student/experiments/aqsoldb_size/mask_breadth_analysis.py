"""
How much of a MEGAN explanation on AqSolDB is a molecule-level signal (the sign and size of the predicted
deviation from the mean, painted over the atoms) and how much tells atoms of one molecule apart?

    PYTHONPATH=<worktree> python mask_breadth_analysis.py [run ...]

A run is the part of the results folder name after 'train_model__megan__aqsoldb_size__', for example
'residual', 'residual__s43' or 'residual__m2'. Without arguments the seed-42 runs of the normal and the
residual arm are analysed. All numbers are computed on the validation split.

Background: the difference-margin objective asks the on-channel's pooled importance (importance divided by
the largest importance of the graph, summed over the atoms) to exceed the off-channel's by
DIFFERENCE_MARGIN_SCALE * |y - mean| / std, and a second term pushes the off-channel's pooled importance
to zero. Together they ask for one colour per molecule over a number of atoms that grows with the size of
the deviation. Per run the script reports

- the margin demand in atoms and how often it exceeds the number of polar atoms of the molecule,
- how closely the net pooled mass follows the demand of the predicted value,
- the share of non-polar aliphatic carbons and of heteroatoms marked positive / negative in molecules with
  at least 20 heavy atoms, by predicted deviation z (the dose-response behind the red non-polar carbons),
- the share of the per-atom net importance variance that lies between molecules,
- how many molecules carry both colours, by |z|,
- a within-molecule contrast that the molecule-level signal cannot produce: the AUC with which the net
  importance ranks N/O/S/P atoms above non-polar carbons inside one molecule,
- the share of molecules in which no atom is marked.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

DEFAULT_RUNS = ['normal', 'residual']
TARGET_COLUMNS = {'logs': 'logs', 'per_volume': 'logs_per_vx', 'residual': 'residual'}
Z_BINS = [(-9, -1), (-1, -0.3), (-0.3, 0.3), (0.3, 1), (1, 9)]
LARGE = 20


def atom_class(atom) -> str:
    if atom.GetSymbol() in ('F', 'Cl', 'Br', 'I'):
        return 'halogen'
    if atom.GetSymbol() not in ('C', 'H'):
        return 'hetero'
    if atom.GetIsAromatic():
        return 'C_aromatic'
    if all(n.GetSymbol() in ('C', 'H') for n in atom.GetNeighbors()):
        return 'C_aliph_nonpolar'
    return 'C_next_to_hetero'


def target_column(run: str) -> str:
    arm = run.split('__')[0]
    if arm.startswith('normal'):
        return TARGET_COLUMNS['logs']
    if arm.startswith('per_volume'):
        return TARGET_COLUMNS['per_volume']
    return TARGET_COLUMNS['residual']


def analyse(run: str, df: pd.DataFrame, split: dict, base_graphs: list, classes: list, n: np.ndarray) -> dict:
    folder = RESULTS / f'train_model__megan__aqsoldb_size__{run}' / 'debug'
    ids, train = split['val'], split['train']
    column = target_column(run)

    graphs = base_graphs
    if (folder / 'graph_attr_stats.json').exists():
        stats = json.load(open(folder / 'graph_attr_stats.json'))
        values = (df.loc[ids, stats['columns']].to_numpy(dtype=float) - np.array(stats['mean'])) / np.array(stats['std'])
        graphs = [{**g, 'graph_attributes': v.astype(np.float32)} for g, v in zip(base_graphs, values)]

    model = Megan.load(str(folder / 'model.ckpt'))
    model.eval()
    scale = float(model.hparams.get('difference_margin_scale', 1.0))
    infos = model.forward_graphs(graphs)
    importance = [np.asarray(i['node_importance']) for i in infos]
    pred = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])

    mean, std = df.loc[train, column].mean(), df.loc[train, column].std()
    z_true = (df.loc[ids, column].to_numpy() - mean) / std
    z = (pred - mean) / std

    red = [(x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]) for x in importance]
    blue = [(x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1]) for x in importance]
    net = [x[:, 1] - x[:, 0] for x in importance]

    # ~ margin demand and the pooled mass as the loss sees it
    n_hetero = np.array([np.isin(c, ['hetero', 'halogen']).sum() for c in classes])
    n_polar = np.array([np.isin(c, ['hetero', 'halogen', 'C_next_to_hetero']).sum() for c in classes])
    demand = scale * np.abs(z_true)
    mass = np.array([x.sum(axis=0) / max(x.max(), 0.01) for x in importance])
    net_mass = mass[:, 1] - mass[:, 0]

    result = {
        'run': run, 'margin_scale': scale, 'target_std': float(std),
        'demand_median': float(np.median(demand)), 'demand_p90': float(np.percentile(demand, 90)),
        'demand_gt_hetero': float(np.mean(demand > n_hetero)), 'demand_gt_polar': float(np.mean(demand > n_polar)),
        'demand_gt_atoms': float(np.mean(demand > n)),
        'net_mass_vs_z_spearman': float(spearmanr(net_mass, z)[0]),
        'net_mass_per_z': float(np.polyfit(z, net_mass, 1)[0]),
        'marked_atoms_mean': float(np.mean([r.sum() + b.sum() for r, b in zip(red, blue)])),
        'marked_share_mean': float(np.mean([(r.sum() + b.sum()) / len(r) for r, b in zip(red, blue)])),
        'empty_masks': float(np.mean([not (r.any() or b.any()) for r, b in zip(red, blue)])),
    }

    # ~ dose-response in large molecules
    large = n >= LARGE
    result['by_z'] = []
    for lo, hi in Z_BINS:
        sel = np.where(large & (z > lo) & (z <= hi))[0]
        row = {'z': f'({lo},{hi}]', 'molecules': int(len(sel))}
        for cls, key in [('C_aliph_nonpolar', 'nonpolar_c'), ('hetero', 'hetero')]:
            total = sum((classes[g] == cls).sum() for g in sel)
            row[f'{key}_red'] = float(sum((red[g] & (classes[g] == cls)).sum() for g in sel) / max(total, 1))
            row[f'{key}_blue'] = float(sum((blue[g] & (classes[g] == cls)).sum() for g in sel) / max(total, 1))
        result['by_z'].append(row)

    # ~ molecule-level share of the per-atom signal
    all_net = np.concatenate(net)
    between = sum(len(x) * (x.mean() - all_net.mean()) ** 2 for x in net)
    result['between_molecule_variance'] = float(between / ((all_net - all_net.mean()) ** 2).sum())
    result['molecule_mean_vs_z_spearman'] = float(spearmanr([x.mean() for x in net], z)[0])

    both = np.array([r.any() and b.any() for r, b in zip(red, blue)])
    result['both_colours'] = {}
    for lo, hi in [(0, 0.3), (0.3, 1), (1, 9)]:
        sel = (np.abs(z) > lo) & (np.abs(z) <= hi) & (n >= 10)
        result['both_colours'][f'({lo},{hi}]'] = float(both[sel].mean())

    # ~ within-molecule contrast
    aucs = {'above': [], 'below': []}
    for g in range(len(ids)):
        polar = classes[g] == 'hetero'
        nonpolar = np.isin(classes[g], ['C_aliph_nonpolar', 'C_aromatic'])
        if polar.sum() >= 1 and nonpolar.sum() >= 2 and n[g] >= 10:
            labels = np.r_[np.ones(polar.sum()), np.zeros(nonpolar.sum())]
            aucs['above' if z[g] > 0 else 'below'].append(roc_auc_score(labels, np.r_[net[g][polar], net[g][nonpolar]]))
    result['within_auc_above'] = float(np.mean(aucs['above']))
    result['within_auc_below'] = float(np.mean(aucs['below']))
    result['within_auc'] = float(np.mean(aucs['above'] + aucs['below']))

    for name in ('logs_scale_metrics.json', 'report.json'):
        if not (folder / name).exists():
            return result
    metrics = json.load(open(folder / 'logs_scale_metrics.json'))
    report = json.load(open(folder / 'report.json'))
    result.update({
        'val_r2': metrics['val']['logs_scale']['r2'], 'val_mae': metrics['val']['logs_scale']['mae'],
        'test_r2': metrics['test']['logs_scale']['r2'], 'test_mae': metrics['test']['logs_scale']['mae'],
        'diag_val': report['overall']['verdict'],
        'auc_val': report['axes']['explanation_accuracy'].get('mean_auc'),
    })
    return result


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    ids = split['val']
    mols = [Chem.MolFromSmiles(df.smiles[i]) for i in ids]
    n = np.array([m.GetNumAtoms() for m in mols])
    classes = [np.array([atom_class(a) for a in m.GetAtoms()]) for m in mols]
    base_graphs = [processing.process(df.smiles[i]) for i in ids]

    results = []
    for run in runs:
        if not (RESULTS / f'train_model__megan__aqsoldb_size__{run}' / 'debug' / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        results.append(analyse(run, df, split, base_graphs, classes, n))

    for r in results:
        print(f'\n=== {r["run"]}  (margin scale {r["margin_scale"]:g}, target std {r["target_std"]:.2f})')
        if 'val_r2' in r:
            print(f'accuracy on logS: val R2 {r["val_r2"]:.3f} MAE {r["val_mae"]:.3f} | test R2 {r["test_r2"]:.3f} '
                  f'MAE {r["test_mae"]:.3f} | diagnostic (val) {r["diag_val"]}, explanation AUC {r["auc_val"]:.3f}')
        print(f'margin demand: median {r["demand_median"]:.1f} atoms, 90th percentile {r["demand_p90"]:.1f}; exceeds the '
              f'heteroatom count in {r["demand_gt_hetero"]:.2f} of molecules, heteroatoms + their carbons in '
              f'{r["demand_gt_polar"]:.2f}, the atom count in {r["demand_gt_atoms"]:.2f}')
        print(f'net pooled mass vs predicted z: Spearman {r["net_mass_vs_z_spearman"]:.2f}, {r["net_mass_per_z"]:.1f} atoms per unit z')
        print(f'marked atoms per molecule: {r["marked_atoms_mean"]:.1f} ({r["marked_share_mean"]:.2f} of the atoms); '
              f'molecules without any marked atom: {r["empty_masks"]:.3f}')
        print(f'molecules >= {LARGE} atoms, by predicted z: non-polar aliphatic C red / blue | heteroatoms (N, O, S, P ...) red / blue')
        for row in r['by_z']:
            print(f'   z in {row["z"]:10s} n {row["molecules"]:3d} | {row["nonpolar_c_red"]:.2f} / {row["nonpolar_c_blue"]:.2f} | '
                  f'{row["hetero_red"]:.2f} / {row["hetero_blue"]:.2f}')
        print(f'between-molecule share of the per-atom net importance variance: {r["between_molecule_variance"]:.2f} '
              f'(molecule mean vs predicted z: Spearman {r["molecule_mean_vs_z_spearman"]:.2f})')
        print('molecules (>= 10 atoms) with both colours, by |z|: '
              + ', '.join(f'{k} {v:.2f}' for k, v in r['both_colours'].items()))
        print(f'within-molecule AUC (N/O/S/P above non-polar carbons): {r["within_auc"]:.2f} '
              f'(predicted above average {r["within_auc_above"]:.2f}, below {r["within_auc_below"]:.2f})')

    with open(DATA_PATH / 'mask_breadth_analysis.json', 'w') as file:
        json.dump(results, file, indent=1)


if __name__ == '__main__':
    main()
