"""
Seed robustness of the normal and the residual AqSolDB size models.

    PYTHONPATH=<worktree> python seed_analysis.py

For every (arm, seed) run found under results/ it collects

- accuracy on logS (validation and test, from logs_scale_metrics.json) and the diagnostic verdict and
  explanation AUC (report.json / report_test.json),
- how much the explanations depend on molecular size on the whole test split: Spearman correlation with
  the heavy-atom count of the mean importance per atom of each channel and of the net channel
  contribution (prediction minus prediction with the channel ablated, summed over both channels), and
  the share of atoms above 0.5 in small (<= 9 heavy atoms) versus large (>= 20) molecules,

and compares the seeds of one arm on the test split with

- explanation stability: for every test molecule with at least 4 atoms, the Pearson correlation of the
  per-atom net importance (channel 1 minus channel 0) between two seeds, averaged over molecules and
  seed pairs; the same number between the normal and the residual arm is the reference level.

Results are written to data/seed_analysis.json and printed as tables.
"""
import json
import pathlib
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

ARMS = ['normal', 'residual']
SEEDS = [42, 43, 44]
SMALL, LARGE = 9, 20


def run_dir(arm: str, seed: int) -> pathlib.Path:
    name = f'train_model__megan__aqsoldb_size__{arm}' + ('' if seed == 42 else f'__s{seed}')
    return RESULTS / name / 'debug'


def main() -> None:
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    test = json.load(open(DATA_PATH / 'split.json'))['test']
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    graphs = [processing.process(df.smiles[i]) for i in test]
    n = np.array([len(g['node_indices']) for g in graphs])
    vx = df.loc[test, 'vx'].to_numpy()
    small, large = n <= SMALL, n >= LARGE

    rows, nets = [], {}
    for arm in ARMS:
        for seed in SEEDS:
            d = run_dir(arm, seed)
            if not (d / 'report_test.json').exists():
                print(f'missing: {arm} seed {seed}')
                continue
            metrics = json.load(open(d / 'logs_scale_metrics.json'))
            val_report = json.load(open(d / 'report.json'))
            test_report = json.load(open(d / 'report_test.json'))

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
    cross = []
    for s_n, s_r in itertools.product(SEEDS, SEEDS):
        if ('normal', s_n) in nets and ('residual', s_r) in nets:
            per_molecule = [np.corrcoef(x, y)[0, 1] for x, y in zip(nets[('normal', s_n)], nets[('residual', s_r)])
                            if len(x) >= 4 and np.std(x) > 1e-6 and np.std(y) > 1e-6]
            cross.append(float(np.mean(per_molecule)))
    stability['normal vs residual'] = cross

    with open(DATA_PATH / 'seed_analysis.json', 'w') as file:
        json.dump({'runs': rows, 'stability': stability}, file, indent=1)

    pd.set_option('display.width', 250)
    print('\n== per run')
    print(table.round(3).to_string(index=False))
    print('\n== mean and std over seeds')
    numeric = [c for c in table.columns if c not in ('arm', 'seed', 'diag_val', 'diag_test')]
    print(table.groupby('arm')[numeric].agg(['mean', 'std']).round(3).T.to_string())
    print('\n== explanation stability (mean per-molecule Pearson of net importance between runs)')
    for key, values in stability.items():
        if not values:
            print(f'{key:34s} (needs at least two runs)')
            continue
        print(f'{key:34s} mean {np.mean(values):.3f}  (n={len(values)}, min {np.min(values):.3f}, max {np.max(values):.3f})')


if __name__ == '__main__':
    main()
