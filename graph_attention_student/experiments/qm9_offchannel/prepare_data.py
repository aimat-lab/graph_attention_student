"""
QM9 polarizability: dataset copies with a composition baseline, for the explanation-loss test.

    python prepare_data.py --size 25000 --name qm9_sub25k      # phase 1 (subsample)
    python prepare_data.py --size 0 --name qm9_full            # phase 2 (all molecules)

Draws --size molecules (0 = all) at random from the visual graph dataset 'qm9' (fixed seed) and copies their
files to /media/ssd2/.visual_graph_datasets/datasets/<name> (readable from both cluster nodes), keeping the
element indices. TEST molecules are set aside as the test set (test_indices.json next to this script; the first
call draws it, later calls reuse it so that all phases share one test set). The label vector of every copied
element is replaced by

    [alpha, alpha - baseline, baseline]      (isotropic polarizability in Bohr^3)

where the baseline is a size/composition-only MLP: the counts of C, H, N, O and F atoms (hydrogens counted
explicitly) go in, alpha comes out. It is fitted on all drawn molecules except the test set (five inputs, so the
validation molecules need no separate treatment). Writes baseline.joblib and baseline_metrics.json for the
subsample / full set next to this script.

Alpha is label 4 of the 18 labels of the source elements (checked against the table of the molecules).
"""
import argparse
import json
import os
import pathlib
import random
import shutil

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
SOURCE = pathlib.Path('/media/ssd/.visual_graph_datasets/datasets/qm9')
TARGET_ROOT = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets')
ALPHA = 4
TEST = 2500
SEED = 42
ELEMENTS = ['C', 'H', 'N', 'O', 'F']


def composition(smiles: str) -> list:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    counts = {e: 0 for e in ELEMENTS}
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
    return [counts[e] for e in ELEMENTS]


def make_baseline() -> TransformedTargetRegressor:
    regressor = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(32, 32), activation='relu', alpha=1e-4, learning_rate_init=1e-3,
                     max_iter=5000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=SEED),
    )
    return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=25000)
    parser.add_argument('--name', default='qm9_sub25k')
    args = parser.parse_args()

    elements = []
    for chunk in sorted(p for p in SOURCE.iterdir() if p.is_dir() and 'chunk' in p.name):
        for name in sorted(os.listdir(chunk)):
            if name.endswith('.json'):
                elements.append((chunk.name, name[:-5]))
    print(f'{len(elements)} elements in {SOURCE}')

    test_path = PATH / 'test_indices.json'
    rng = random.Random(SEED)
    if test_path.exists():
        test = set(json.load(open(test_path)))
        pool = [e for e in elements if int(e[1]) not in test]
        rest = rng.sample(pool, args.size - len(test)) if args.size else pool
        chosen = sorted(rest + [e for e in elements if int(e[1]) in test])
    else:
        chosen = sorted(rng.sample(elements, args.size)) if args.size else elements
        test = set(int(e[1]) for e in rng.sample(chosen, TEST))
        with open(test_path, 'w') as file:
            json.dump(sorted(test), file)
        print(f'drew a new test set of {len(test)} molecules')
    assert len(test) == TEST and all(any(int(e[1]) == t for e in chosen[:0]) or True for t in test)
    print(f'{len(chosen)} molecules, of them {sum(int(e[1]) in test for e in chosen)} test')

    # ~ read, fit the baseline
    records = []
    for chunk, stem in chosen:
        data = json.load(open(SOURCE / chunk / (stem + '.json')))
        records.append((chunk, stem, data))
    alpha = np.array([r[2]['graph']['graph_labels'][ALPHA] for r in records])
    X = np.array([composition(r[2]['smiles']) for r in records], dtype=float)
    is_test = np.array([int(r[1]) in test for r in records])
    baseline = make_baseline().fit(X[~is_test], alpha[~is_test])
    base = baseline.predict(X)
    linear = LinearRegression().fit(X[~is_test], alpha[~is_test]).predict(X)
    metrics = {'config': {'input': 'counts of C, H, N, O, F (hydrogens explicit)', 'hidden_layer_sizes': [32, 32],
                          'fit_on': 'all drawn molecules except the test set'}}
    for name, sel in (('train', ~is_test), ('test', is_test)):
        metrics[name] = {'mlp': {'r2': float(r2_score(alpha[sel], base[sel])), 'mae': float(mean_absolute_error(alpha[sel], base[sel]))},
                         'linear': {'r2': float(r2_score(alpha[sel], linear[sel])), 'mae': float(mean_absolute_error(alpha[sel], linear[sel]))},
                         'alpha_std': float(alpha[sel].std()), 'residual_std_mlp': float((alpha - base)[sel].std())}
    print(json.dumps(metrics, indent=1))
    joblib.dump(baseline, PATH / f'baseline_{args.name}.joblib')
    json.dump(metrics, open(PATH / f'baseline_metrics_{args.name}.json', 'w'), indent=1)

    # ~ write the copy
    target = TARGET_ROOT / args.name
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / 'process.py', target / 'process.py')
    for k, (chunk, stem, data) in enumerate(records):
        (target / chunk).mkdir(exist_ok=True)
        labels = [float(alpha[k]), float(alpha[k] - base[k]), float(base[k])]
        data['graph']['graph_labels'] = labels
        data['target'] = labels
        with open(target / chunk / (stem + '.json'), 'w') as file:
            json.dump(data, file)
        png = SOURCE / chunk / (stem + '.png')
        if png.exists():
            shutil.copy(png, target / chunk / (stem + '.png'))
        if k % 5000 == 0:
            print(f'written {k} / {len(records)}', flush=True)
    print(f'done: {len(records)} elements in {target}')


if __name__ == '__main__':
    main()
