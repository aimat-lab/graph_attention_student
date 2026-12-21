"""
Stage B of the AqSolDB size-objective data: featurize, merge graph duplicates, split, fit the
size-only MLP and write the three training targets.

Runs in the project venv, after compute_mcgowan.py (stage A) has written data/aqsoldb_stage_a.csv:

    python prepare_data.py

Outputs (all in data/):

- ``aqsoldb_size.csv``: one row per molecule with an explicit ``index`` column and the targets
    - ``logs``         measured logS (log10 mol/L), the normal objective
    - ``logs_per_vx``  logS divided by the McGowan volume vx (units of 100 cm^3/mol), the
                       per-volume objective
    - ``residual``     logS minus the size-only MLP's prediction, the residual objective
  plus ``vx``, ``size_mlp`` (the MLP prediction) and provenance columns.
- ``split.json``: the train / val / test indices shared by all three MEGAN models; the experiments
  read it through their train_test_split hook, so the MLP below is fit on exactly MEGAN's training
  molecules and nothing else.
- ``size_mlp.joblib`` + ``size_mlp_metrics.json`` + ``size_mlp_fit.png``: the size-only baseline.

Graph duplicates: MEGAN's featurization (assets/molecule_processing.py) encodes bond E/Z stereo but
not atom chirality, so enantiomers and diastereomers become identical graphs. Molecules whose
canonical SMILES coincide once atom chiral tags are cleared are therefore merged into one row with
their mean logS, so that no graph appears twice or on both sides of the split.
"""
import os
import sys
import json
import pathlib

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from visual_graph_datasets.util import dynamic_import

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
STAGE_A_PATH = DATA_PATH / 'aqsoldb_stage_a.csv'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

SEED = 42
# As the vgd_torch__megan__aqsoldb__rdt_port reference run: 1000 test molecules, then 10% of the
# remainder for validation.
NUM_TEST = 1000
VAL_FRACTION = 0.1


def graph_key(smiles: str) -> str:
    """Canonical SMILES with atom chirality cleared (bond E/Z kept, as the featurization does)."""
    mol = Chem.MolFromSmiles(smiles)
    for atom in mol.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return Chem.MolToSmiles(mol)


def make_size_mlp() -> TransformedTargetRegressor:
    regressor = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 32),
            activation='relu',
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=5000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=SEED,
        ),
    )
    return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'n': int(len(y_true)),
    }


def main() -> int:
    df = pd.read_csv(STAGE_A_PATH)
    print(f'stage A rows: {len(df)}')

    # ~ featurization check with the pipeline's own processing and filter
    module = dynamic_import(str(PROCESSING_PATH), 'process')
    processing = module.processing
    ok = []
    for smiles in df.smiles:
        mol = Chem.MolFromSmiles(smiles)
        if '.' in smiles or mol is None or mol.GetNumAtoms() <= 1:
            ok.append(False)
            continue
        try:
            processing.process(smiles)
            ok.append(True)
        except Exception as exc:
            print(f' ! featurization failed for {smiles}: {exc}')
            ok.append(False)
    ok = np.array(ok)
    print(f'featurization / filter failures: {(~ok).sum()}')
    df = df[ok].reset_index(drop=True)

    # ~ merge molecules that are the same graph for MEGAN
    df['graph_key'] = [graph_key(s) for s in df.smiles]
    grouped = df.groupby('graph_key', sort=False)
    vx_range = grouped.vx.agg(lambda s: s.max() - s.min())
    assert (vx_range < 1e-9).all(), 'merged graphs must share their McGowan volume'
    merged = pd.DataFrame({
        'smiles': grouped.smiles.first().values,
        'inchikey': grouped.inchikey.agg(lambda s: ';'.join(s)).values,
        'logs': grouped.logs.mean().values,
        'vx': grouped.vx.first().values,
        'num_merged': grouped.size().values,
        'logs_spread_graph': grouped.logs.agg(lambda s: s.max() - s.min()).values,
        'logs_spread_inchikey': grouped.logs_spread.max().values,
        'source_ids': grouped.source_ids.agg(lambda s: ';'.join(s)).values,
    })
    num_groups = int((merged.num_merged > 1).sum())
    print(f'graph-identical groups merged: {num_groups} groups, '
          f'{int(merged.num_merged[merged.num_merged > 1].sum())} molecules -> {len(merged)} rows; '
          f'logS spread in merged groups: median {merged.logs_spread_graph[merged.num_merged > 1].median():.3f}, '
          f'> 1.0: {int((merged.logs_spread_graph > 1.0).sum())}')
    merged.insert(0, 'index', np.arange(len(merged)))

    # ~ split, shared by all three MEGAN models
    rng = np.random.RandomState(SEED)
    permutation = rng.permutation(len(merged))
    test_indices = sorted(permutation[:NUM_TEST].tolist())
    rest = permutation[NUM_TEST:]
    num_val = int(VAL_FRACTION * len(rest))
    val_indices = sorted(rest[:num_val].tolist())
    train_indices = sorted(rest[num_val:].tolist())
    assert not (set(train_indices) & set(val_indices) or set(train_indices) & set(test_indices)
                or set(val_indices) & set(test_indices))
    print(f'split: {len(train_indices)} train, {len(val_indices)} val, {len(test_indices)} test')

    # ~ size-only MLP, fit on the training molecules only
    x = merged[['vx']].to_numpy()
    y = merged.logs.to_numpy()
    mlp = make_size_mlp()
    mlp.fit(x[train_indices], y[train_indices])
    size_pred = mlp.predict(x)
    mlp_metrics = {
        name: metrics(y[idx], size_pred[idx])
        for name, idx in [('train', train_indices), ('val', val_indices), ('test', test_indices)]
    }
    mlp_metrics['config'] = {
        'input': 'vx (McGowan volume, 100 cm^3/mol), standardised',
        'hidden_layer_sizes': [32, 32],
        'target': 'logs, standardised (TransformedTargetRegressor)',
        'fit_on': 'train split only',
        'n_iter': int(mlp.regressor_[-1].n_iter_),
    }
    print('size-only MLP:', {k: v for k, v in mlp_metrics.items() if k != 'config'})

    merged['size_mlp'] = size_pred
    merged['logs_per_vx'] = merged.logs / merged.vx
    merged['residual'] = merged.logs - merged.size_mlp

    for column in ['logs', 'logs_per_vx', 'residual']:
        values = merged[column].to_numpy()
        corr = np.corrcoef(values, merged.vx)[0, 1]
        print(f'{column:12s} mean {values.mean():7.3f}  std {values.std():6.3f}  '
              f'min {values.min():7.3f}  max {values.max():7.3f}  pearson r with vx {corr:6.3f}')

    columns = ['index', 'smiles', 'logs', 'logs_per_vx', 'residual', 'vx', 'size_mlp',
               'num_merged', 'logs_spread_graph', 'logs_spread_inchikey', 'inchikey', 'source_ids']
    merged[columns].to_csv(DATA_PATH / 'aqsoldb_size.csv', index=False)
    with open(DATA_PATH / 'split.json', 'w') as file:
        json.dump({
            'seed': SEED,
            'num_test': NUM_TEST,
            'val_fraction': VAL_FRACTION,
            'train': train_indices,
            'val': val_indices,
            'test': test_indices,
        }, file)
    joblib.dump(mlp, DATA_PATH / 'size_mlp.joblib')
    with open(DATA_PATH / 'size_mlp_metrics.json', 'w') as file:
        json.dump(mlp_metrics, file, indent=2)

    # ~ figure: logS against vx with the MLP curve
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(merged.vx[train_indices], y[train_indices], s=4, alpha=0.3, color='grey', label='train')
    ax.scatter(merged.vx[test_indices], y[test_indices], s=4, alpha=0.5, color='tab:blue', label='test')
    grid = np.linspace(merged.vx.min(), merged.vx.max(), 400).reshape(-1, 1)
    ax.plot(grid[:, 0], mlp.predict(grid), color='tab:red', lw=2,
            label=f"size-only MLP (test R$^2$ {mlp_metrics['test']['r2']:.2f})")
    ax.set_xlabel('McGowan volume $V_x$ (100 cm$^3$/mol)')
    ax.set_ylabel('logS (log$_{10}$ mol/L)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(DATA_PATH / 'size_mlp_fit.png', dpi=150)

    print(f'wrote {DATA_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
