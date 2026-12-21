"""
Compare the residual models that get the size as a graph-level input (concat, offset) with the plain
residual model and the normal model (all seed 42).

    PYTHONPATH=<worktree> python sizein_analysis.py

Reports, per model,
- accuracy on logS and the diagnostic verdict / explanation AUC (from the run archives),
- size dependence of the explanations on the test split: Spearman of the mean per-atom importance of the
  positive channel and of the net channel contribution with the heavy-atom count,
- on the validation split: the share of non-polar aliphatic carbons, aromatic carbons and heteroatoms
  marked positive / negative, by molecule size (the check behind the red non-polar carbons),
- whether the explanations drift back towards the normal model: the mean per-molecule Pearson correlation
  of the per-atom net importance (positive minus negative channel) with the normal model's and with the
  plain residual model's, on the validation split,
- where the size compensation lives: for the models with a graph-level input, the Spearman correlation of
  the output with all channels ablated with the molecule's volume, and the std of that output.
"""
import json
import pathlib

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

MODELS = {
    'normal': 'train_model__megan__aqsoldb_size__normal',
    'residual': 'train_model__megan__aqsoldb_size__residual',
    'residual+concat': 'train_model__megan__aqsoldb_size__residual_in_concat',
    'residual+offset': 'train_model__megan__aqsoldb_size__residual_in_offset',
}
BINS = [('<=9', 0, 9), ('10-14', 10, 14), ('15-19', 15, 19), ('>=20', 20, 99)]


def atom_class(atom) -> str:
    if atom.GetSymbol() not in ('C', 'H'):
        return 'hetero'
    if atom.GetIsAromatic():
        return 'C_aromatic'
    if all(n.GetSymbol() in ('C', 'H') for n in atom.GetNeighbors()):
        return 'C_aliph_nonpolar'
    return 'C_next_to_hetero'


def main() -> None:
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing

    def build(ids, stats):
        graphs = []
        for i in ids:
            g = processing.process(df.smiles[i])
            if stats is not None:
                z = (df.loc[i, stats['columns']].to_numpy(dtype=float) - np.array(stats['mean'])) / np.array(stats['std'])
                g['graph_attributes'] = z.astype(np.float32)
            graphs.append(g)
        return graphs

    val_ids, test_ids = split['val'], split['test']
    mols_val = [Chem.MolFromSmiles(df.smiles[i]) for i in val_ids]
    n_val = np.array([m.GetNumAtoms() for m in mols_val])
    n_test = np.array([Chem.MolFromSmiles(df.smiles[i]).GetNumAtoms() for i in test_ids])
    classes_val = [[atom_class(a) for a in m.GetAtoms()] for m in mols_val]

    net_val = {}
    rows, shares = [], []
    for name, folder in MODELS.items():
        d = RESULTS / folder / 'debug'
        if not (d / 'report_test.json').exists():
            print(f'missing: {name}')
            continue
        stats = json.load(open(d / 'graph_attr_stats.json')) if (d / 'graph_attr_stats.json').exists() else None
        model = Megan.load(str(d / 'model.ckpt'))
        model.eval()

        # ~ size dependence on the test split
        graphs_test = build(test_ids, stats)
        imp = [np.asarray(i['node_importance']) for i in model.forward_graphs(graphs_test)]
        mean1 = np.array([x[:, 1].mean() for x in imp])
        dev = model.leave_one_out_deviations(graphs_test)[:, 0, :]
        net = dev[:, 0] + dev[:, 1]

        metrics = json.load(open(d / 'logs_scale_metrics.json'))
        vrep, trep = json.load(open(d / 'report.json')), json.load(open(d / 'report_test.json'))
        row = {
            'model': name,
            'test_r2': metrics['test']['logs_scale']['r2'], 'test_mae': metrics['test']['logs_scale']['mae'],
            'val_r2': metrics['val']['logs_scale']['r2'],
            'diag': f"{vrep['overall']['verdict']}/{trep['overall']['verdict']}",
            'auc_val': vrep['axes']['explanation_accuracy'].get('mean_auc'),
            'auc_test': trep['axes']['explanation_accuracy'].get('mean_auc'),
            'rho_n_mean_ch1': float(spearmanr(n_test, mean1)[0]),
            'rho_n_net_contribution': float(spearmanr(n_test, net)[0]),
        }

        # ~ validation split: mask shares by atom class and size, per-atom net importance
        graphs_val = build(val_ids, stats)
        imp_val = [np.asarray(i['node_importance']) for i in model.forward_graphs(graphs_val)]
        net_val[name] = [x[:, 1] - x[:, 0] for x in imp_val]
        for gi in range(len(val_ids)):
            pos = (imp_val[gi][:, 1] >= 0.5) & (imp_val[gi][:, 1] >= imp_val[gi][:, 0])
            neg = (imp_val[gi][:, 0] >= 0.5) & (imp_val[gi][:, 0] > imp_val[gi][:, 1])
            for k, c in enumerate(classes_val[gi]):
                shares.append((name, n_val[gi], c, bool(pos[k]), bool(neg[k])))

        # ~ where does the size compensation live: output with every channel ablated
        if stats is not None:
            outs = []
            for data in model._loader_from_graphs(graphs_val, batch_size=256):
                mask = torch.zeros((data.x.shape[0], model.num_channels))
                outs.append(model.forward(data, node_mask=mask)['graph_output'].detach().numpy()[:, 0])
            out = np.concatenate(outs)
            vx = df.loc[val_ids, 'vx'].to_numpy()
            row['ablated_output_std'] = float(out.std())
            row['ablated_output_rho_vx'] = float(spearmanr(out, vx)[0])
        rows.append(row)
        print(f'collected {name}')

    pd.set_option('display.width', 250)
    print('\n== accuracy, diagnostic and size dependence of the explanations')
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    s = pd.DataFrame(shares, columns=['model', 'n', 'cls', 'pos', 'neg'])
    s['bin'] = pd.cut(s.n, [0, 9, 14, 19, 99], labels=[b[0] for b in BINS])
    for cls in ['C_aliph_nonpolar', 'C_aromatic', 'hetero']:
        t = s[s.cls == cls].groupby(['model', 'bin'], observed=True)[['pos', 'neg']].mean().unstack('model').round(2)
        print(f'\n== {cls}: share marked positive (red) / negative (blue) by size, validation molecules')
        print(t.to_string())

    print('\n== per-molecule Pearson of the per-atom net importance with other models (validation molecules)')
    for name in net_val:
        line = []
        for other in ('normal', 'residual'):
            if other in net_val and other != name:
                vals = [np.corrcoef(a, b)[0, 1] for a, b in zip(net_val[name], net_val[other])
                        if len(a) >= 4 and np.std(a) > 1e-6 and np.std(b) > 1e-6]
                line.append(f'with {other}: {np.mean(vals):.3f}')
        print(f'{name:18s} ' + '   '.join(line))


if __name__ == '__main__':
    main()
