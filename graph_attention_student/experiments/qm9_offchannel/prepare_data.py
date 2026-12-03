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

--baseline environment replaces the element counts by the counts of atom environments (element, hybridisation,
aromaticity, number of hydrogens, membership of three- and four-membered rings, sorted neighbour elements of
every heavy atom, plus the total hydrogen count); they are vectorised on the training molecules and standardised,
and the same kind of MLP is fitted on them. --like NAME takes the molecules from an existing copy (same
molecules and test set as that copy), so that arms on different baselines are comparable.
"""
import argparse
import json
import os
import pathlib
import random
import shutil

from collections import Counter

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_extraction import DictVectorizer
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


def environment(smiles: str) -> dict:
    """Counts of atom environments of a molecule (see the module docstring)."""
    mol = Chem.MolFromSmiles(smiles)
    counts = Counter()
    for a in mol.GetAtoms():
        counts[str((a.GetSymbol(), str(a.GetHybridization()), a.GetIsAromatic(), a.GetTotalNumHs(), a.IsInRingSize(3),
                    a.IsInRingSize(4), tuple(sorted(n.GetSymbol() for n in a.GetNeighbors()))))] += 1
    counts['H total'] = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    return dict(counts)


def hybridisation(smiles: str) -> dict:
    """Counts of (element, hybridisation, aromatic) per heavy atom plus the total hydrogen count."""
    mol = Chem.MolFromSmiles(smiles)
    counts = Counter(str((a.GetSymbol(), str(a.GetHybridization()), a.GetIsAromatic())) for a in mol.GetAtoms())
    counts['H total'] = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    return dict(counts)


def make_baseline(kind: str = 'composition') -> TransformedTargetRegressor:
    regressor = make_pipeline(
        *([DictVectorizer(sparse=False)] if kind in ('environment', 'hybridisation') else []),
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64) if kind in ('environment', 'hybridisation') else (32, 32), activation='relu',
                     alpha=1.0 if kind == 'hybridisation' else 1e-4, learning_rate_init=1e-3,
                     max_iter=5000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=SEED),
    )
    return TransformedTargetRegressor(regressor=regressor, transformer=StandardScaler())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=25000)
    parser.add_argument('--name', default='qm9_sub25k')
    parser.add_argument('--baseline', default='composition', choices=['composition', 'environment', 'hybridisation'])
    parser.add_argument('--like', default=None, help='take the molecules from this existing copy')
    args = parser.parse_args()

    elements = []
    for chunk in sorted(p for p in SOURCE.iterdir() if p.is_dir() and 'chunk' in p.name):
        for name in sorted(os.listdir(chunk)):
            if name.endswith('.json'):
                elements.append((chunk.name, name[:-5]))
    print(f'{len(elements)} elements in {SOURCE}')

    test_path = PATH / 'test_indices.json'
    rng = random.Random(SEED)
    if args.like:
        like = TARGET_ROOT / args.like
        stems = {f.stem: c.name for c in like.iterdir() if c.is_dir() and 'chunk' in c.name for f in c.iterdir() if f.suffix == '.json'}
        chosen = sorted((chunk, stem) for stem, chunk in stems.items())
        test = set(json.load(open(test_path)))
        assert all(str(t).zfill(7) in stems for t in test), 'the test molecules must be part of the copy'
    elif test_path.exists():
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
    assert len(test) == TEST
    print(f'{len(chosen)} molecules, of them {sum(int(e[1]) in test for e in chosen)} test')

    # ~ read, fit the baseline
    records = []
    for chunk, stem in chosen:
        data = json.load(open(SOURCE / chunk / (stem + '.json')))
        records.append((chunk, stem, data))
    alpha = np.array([r[2]['graph']['graph_labels'][ALPHA] for r in records])
    is_test = np.array([int(r[1]) in test for r in records])
    if args.baseline == 'environment':
        X = [environment(r[2]['smiles']) for r in records]
        train_idx = np.where(~is_test)[0]
        baseline = make_baseline('environment').fit([X[i] for i in train_idx], alpha[train_idx])
        base = baseline.predict(X)
        # Cross-fitting: the MLP has enough capacity to fit its own training molecules (residual std 0.77 on them,
        # 1.3 on the test molecules), so the baseline of a non-test molecule is predicted by a model fitted on the
        # other folds; the test molecules keep the prediction of the model fitted on all non-test molecules.
        for fold in np.array_split(np.random.default_rng(SEED).permutation(train_idx), 5):
            rest = np.setdiff1d(train_idx, fold)
            fold_model = make_baseline('environment').fit([X[i] for i in rest], alpha[rest])
            base[fold] = fold_model.predict([X[i] for i in fold])
        vec = DictVectorizer(sparse=False).fit([x for x, t in zip(X, is_test) if not t])
        linear = LinearRegression().fit(vec.transform([x for x, t in zip(X, is_test) if not t]), alpha[~is_test]).predict(vec.transform(X))
        description = 'counts of atom environments (element, hybridisation, aromatic, H count, small rings, neighbour elements), cross-fitted'
        sizes = [64, 64]
    elif args.baseline == 'hybridisation':
        # Regularised (weight decay 1): train and test residuals are equally large (1.95 and 1.92 Bohr^3), no cross-fitting needed.
        X = [hybridisation(r[2]['smiles']) for r in records]
        train_idx = np.where(~is_test)[0]
        baseline = make_baseline('hybridisation').fit([X[i] for i in train_idx], alpha[train_idx])
        base = baseline.predict(X)
        vec = DictVectorizer(sparse=False).fit([X[i] for i in train_idx])
        linear = LinearRegression().fit(vec.transform([X[i] for i in train_idx]), alpha[train_idx]).predict(vec.transform(X))
        description = 'counts of (element, hybridisation, aromatic) per heavy atom and the total H count; MLP with weight decay 1'
        sizes = [64, 64]
    else:
        X = np.array([composition(r[2]['smiles']) for r in records], dtype=float)
        baseline = make_baseline().fit(X[~is_test], alpha[~is_test])
        base = baseline.predict(X)
        linear = LinearRegression().fit(X[~is_test], alpha[~is_test]).predict(X)
        description = 'counts of C, H, N, O, F (hydrogens explicit)'
        sizes = [32, 32]
    metrics = {'config': {'input': description, 'hidden_layer_sizes': sizes,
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
