"""
Seed robustness of the normal and the residual model at margin scale 8 and 2 (normal__m2, residual__m2) and of
the residual + size input (concat) model on AqSolDB.

    PYTHONPATH=<worktree> python seed_analysis.py

For every (arm, seed) run found under results/ it collects

- accuracy on logS (validation and test, from logs_scale_metrics.json) and the diagnostic verdict and
  explanation AUC (report.json / report_test.json),
- how much the explanations depend on molecular size on the whole test split: Spearman correlation with
  the heavy-atom count of the mean importance per atom of each channel and of the net channel
  contribution (prediction minus prediction with the channel ablated, summed over both channels), and
  the share of atoms above 0.5 in small (<= 9 heavy atoms) versus large (>= 20) molecules,

- on the validation split: the share of molecules in which no atom is marked (no importance >= 0.5), and
  the share of non-polar aliphatic carbons, aromatic carbons and heteroatoms marked positive / negative,
  by molecule size (the check behind the red marks on non-polar carbons of large molecules),

and compares the seeds of one arm on the test split with

- explanation stability: for every test molecule with at least 4 atoms, the Pearson correlation of the
  per-atom net importance (channel 1 minus channel 0) between two seeds, averaged over molecules and
  seed pairs; the same number between two different arms is the reference level.

Results are written to data/seed_analysis.json and printed as tables.
"""
import json
import pathlib
import itertools

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

ARMS = ['normal', 'normal__m2', 'residual', 'residual__m2', 'residual_in_concat']
SEEDS = [42, 43, 44]
SMALL, LARGE = 9, 20
BINS = ['<=9', '10-14', '15-19', '>=20']
CLASSES = ['C_aliph_nonpolar', 'C_aromatic', 'hetero']


def atom_class(atom) -> str:
    if atom.GetSymbol() not in ('C', 'H'):
        return 'hetero'
    if atom.GetIsAromatic():
        return 'C_aromatic'
    if all(n.GetSymbol() in ('C', 'H') for n in atom.GetNeighbors()):
        return 'C_aliph_nonpolar'
    return 'C_next_to_hetero'


def with_graph_attributes(graphs: list, ids: list, df: pd.DataFrame, stats) -> list:
    """Adds the standardised graph-level inputs of a run (graph_attr_stats.json) to copies of the graphs."""
    if stats is None:
        return graphs
    mean, std = np.array(stats['mean']), np.array(stats['std'])
    values = (df.loc[ids, stats['columns']].to_numpy(dtype=float) - mean) / std
    return [{**g, 'graph_attributes': z.astype(np.float32)} for g, z in zip(graphs, values)]


def run_dir(arm: str, seed: int) -> pathlib.Path:
    name = f'train_model__megan__aqsoldb_size__{arm}' + ('' if seed == 42 else f'__s{seed}')
    return RESULTS / name / 'debug'


def main() -> None:
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    test, val = split['test'], split['val']
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    base_graphs = [processing.process(df.smiles[i]) for i in test]
    n = np.array([len(g['node_indices']) for g in base_graphs])
    small, large = n <= SMALL, n >= LARGE

    base_graphs_val = [processing.process(df.smiles[i]) for i in val]
    mols_val = [Chem.MolFromSmiles(df.smiles[i]) for i in val]
    n_val = np.array([m.GetNumAtoms() for m in mols_val])
    classes_val = [[atom_class(a) for a in m.GetAtoms()] for m in mols_val]

    rows, nets, shares = [], {}, []
    for arm in ARMS:
        for seed in SEEDS:
            d = run_dir(arm, seed)
            if not (d / 'report_test.json').exists():
                print(f'missing: {arm} seed {seed}')
                continue
            metrics = json.load(open(d / 'logs_scale_metrics.json'))
            val_report = json.load(open(d / 'report.json'))
            test_report = json.load(open(d / 'report_test.json'))

            stats = json.load(open(d / 'graph_attr_stats.json')) if (d / 'graph_attr_stats.json').exists() else None
            graphs = with_graph_attributes(base_graphs, test, df, stats)
            graphs_val = with_graph_attributes(base_graphs_val, val, df, stats)

            model = Megan.load(str(d / 'model.ckpt'))
            model.eval()
            infos = model.forward_graphs(graphs)
            importance = [np.asarray(i['node_importance']) for i in infos]
            mean0 = np.array([x[:, 0].mean() for x in importance])
            mean1 = np.array([x[:, 1].mean() for x in importance])
            frac1 = np.array([(x[:, 1] > 0.5).mean() for x in importance])
            deviations = model.leave_one_out_deviations(graphs)[:, 0, :]
            net = deviations[:, 0] + deviations[:, 1]
            nets[(arm, seed)] = [x[:, 1] - x[:, 0] for x in importance]

            # ~ validation split: unmarked molecules and marks per atom class
            importance_val = [np.asarray(i['node_importance']) for i in model.forward_graphs(graphs_val)]
            empty = np.array([(x.max(axis=1) < 0.5).all() for x in importance_val])
            for gi, x in enumerate(importance_val):
                pos = (x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0])
                neg = (x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1])
                for k, c in enumerate(classes_val[gi]):
                    shares.append((arm, seed, n_val[gi], c, bool(pos[k]), bool(neg[k])))

            rows.append({
                'arm': arm, 'seed': seed,
                'val_r2': metrics['val']['logs_scale']['r2'], 'val_mae': metrics['val']['logs_scale']['mae'],
                'test_r2': metrics['test']['logs_scale']['r2'], 'test_mae': metrics['test']['logs_scale']['mae'],
                'test_rmse': metrics['test']['logs_scale']['rmse'],
                'diag_val': val_report['overall']['verdict'], 'diag_test': test_report['overall']['verdict'],
                'auc_val': val_report['axes']['explanation_accuracy'].get('mean_auc'),
                'auc_test': test_report['axes']['explanation_accuracy'].get('mean_auc'),
                'rho_n_mean_ch1': float(spearmanr(n, mean1)[0]),
                'rho_n_mean_ch0': float(spearmanr(n, mean0)[0]),
                'rho_n_net_contribution': float(spearmanr(n, net)[0]),
                'ch1_atoms_small': float(frac1[small].mean()), 'ch1_atoms_large': float(frac1[large].mean()),
                'empty_masks_val': float(empty.mean()), 'empty_masks_val_large': float(empty[n_val >= LARGE].mean()),
            })
            print(f'collected {arm} seed {seed}')

    table = pd.DataFrame(rows)

    stability = {}
    for arm in ARMS:
        seeds = [s for s in SEEDS if (arm, s) in nets]
        values = []
        for a, b in itertools.combinations(seeds, 2):
            per_molecule = [np.corrcoef(x, y)[0, 1] for x, y in zip(nets[(arm, a)], nets[(arm, b)])
                            if len(x) >= 4 and np.std(x) > 1e-6 and np.std(y) > 1e-6]
            values.append(float(np.mean(per_molecule)))
        stability[f'{arm} vs {arm} (other seed)'] = values
    for arm_a, arm_b in itertools.combinations(ARMS, 2):
        cross = []
        for s_a, s_b in itertools.product(SEEDS, SEEDS):
            if (arm_a, s_a) in nets and (arm_b, s_b) in nets:
                per_molecule = [np.corrcoef(x, y)[0, 1] for x, y in zip(nets[(arm_a, s_a)], nets[(arm_b, s_b)])
                                if len(x) >= 4 and np.std(x) > 1e-6 and np.std(y) > 1e-6]
                cross.append(float(np.mean(per_molecule)))
        stability[f'{arm_a} vs {arm_b}'] = cross

    # ~ marks per atom class and molecule size: mean over the seeds of an arm, with the range of the seeds
    s = pd.DataFrame(shares, columns=['arm', 'seed', 'n', 'cls', 'pos', 'neg'])
    s['bin'] = pd.cut(s.n, [0, 9, 14, 19, 999], labels=BINS)
    per_seed = s.groupby(['arm', 'seed', 'cls', 'bin'], observed=True)[['pos', 'neg']].mean().reset_index()
    class_shares = per_seed.to_dict(orient='records')

    with open(DATA_PATH / 'seed_analysis.json', 'w') as file:
        json.dump({'runs': rows, 'stability': stability, 'class_shares': class_shares}, file, indent=1)

    pd.set_option('display.width', 250)
    print('\n== per run')
    print(table.round(3).to_string(index=False))
    print('\n== mean and std over seeds')
    numeric = [c for c in table.columns if c not in ('arm', 'seed', 'diag_val', 'diag_test')]
    print(table.groupby('arm')[numeric].agg(['mean', 'std']).round(3).T.to_string())
    for cls in CLASSES:
        print(f'\n== {cls}: share marked positive (red) / negative (blue) on validation molecules, '
              f'mean over seeds [min-max]')
        sub = per_seed[per_seed.cls == cls]
        for arm in ARMS:
            for b in BINS:
                t = sub[(sub.arm == arm) & (sub.bin == b)]
                if len(t):
                    print(f'{arm:20s} {b:6s} red {t.pos.mean():.2f} [{t.pos.min():.2f}-{t.pos.max():.2f}]   '
                          f'blue {t.neg.mean():.2f} [{t.neg.min():.2f}-{t.neg.max():.2f}]')

    print('\n== explanation stability (mean per-molecule Pearson of net importance between runs)')
    for key, values in stability.items():
        if not values:
            print(f'{key:34s} (needs at least two runs)')
            continue
        print(f'{key:34s} mean {np.mean(values):.3f}  (n={len(values)}, min {np.min(values):.3f}, max {np.max(values):.3f})')


if __name__ == '__main__':
    main()
