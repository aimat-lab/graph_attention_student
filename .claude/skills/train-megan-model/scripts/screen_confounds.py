#!/usr/bin/env python
"""
Screen a dataset for global confounds: how much of the target can be predicted from a few named global
properties of the molecule alone (size, composition, polarity, ...), without looking at the structure?

A property that predicts a large share of the target dominates what a MEGAN model learns, and its explanation
channels then mostly show that property. A *global baseline* (``BASELINE`` in the training experiment) takes it
out, so that the channels show what a molecule has beyond it. This script is the cheap check that tells the
user which properties, if any, are worth that. It trains no MEGAN model and runs in about a minute.

Usage (inside the project venv, from the repository root):

    python .claude/skills/train-megan-model/scripts/screen_confounds.py \\
        --csv data.csv --smiles-column smiles --target-column logS [--out screening.json]

What it does:

1. Reads the CSV exactly like ``train_model__megan.py`` does (rows with unparseable SMILES or a blank target are
   dropped and counted), with the same Processing the experiment uses.
2. Computes every property of ``processing.list_global_properties()``: the pool a ``BASELINE`` can use.
3. Fits, for each property alone, the two regressors a baseline would use (a ridge regression and a small
   regularised MLP) on a training split and reports R2 on the held-out validation split.
4. Does the same for all properties together (an upper bound) and for a small greedy set of properties.
5. Fits the suggested set through ``GlobalBaseline`` itself, the code the training run uses, and reports its
   overfitting check.
6. Prints a ``BASELINE`` dict that can be pasted into the sub-experiment.

Each property is tagged with a *kind*. ``size``, ``composition`` and ``topology`` describe the molecule as a
whole. ``chemistry`` properties (Crippen logP and molar refractivity, polar surface area, surface area,
hydrogen bond counts) weight every atom by its chemical environment, so they are sums of local group
contributions and already encode which groups matter: taking one out removes the local evidence that the
explanations are meant to show. They are ranked and reported, but the suggested set is chosen from the other
kinds unless ``--greedy-over all`` is given. The tags are a heuristic; the user decides what is a confound.

The split here is a random one of this script, not the split of the experiment, so the numbers estimate what a
baseline would explain; they are not the numbers the later run will report.

Regression with a single target only: a baseline is not supported for classification or several targets.
"""
import argparse
import csv
import json
import sys
import time
import typing as t
import warnings

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# The MLP of the validated QM9 baseline runs (alpha 1 is the weight decay that kept it from overfitting).
MLP_KWARGS: dict = {
    'hidden_layer_sizes': [64, 64],
    'alpha': 1.0,
    'max_iter': 3000,
    'early_stopping': True,
    'validation_fraction': 0.1,
    'n_iter_no_change': 50,
    'random_state': 42,
}
RIDGE_KWARGS: dict = {'alpha': 1.0}
# Use the ridge regression in the suggestion unless the MLP explains clearly more.
MLP_GAIN_FOR_SUGGESTION: float = 0.02
# A property is only added to the greedy set if it raises the cross-validated R2 by at least this much.
GREEDY_MIN_GAIN: float = 0.01
# Below this validation R2 the properties together explain next to nothing.
NEGLIGIBLE_R2: float = 0.05


KINDS: t.Dict[str, str] = {}
for _kind, _names in {
    'size': 'heavy_atoms num_nodes num_edges num_bonds num_atoms_with_h molecular_weight num_valence_electrons',
    'composition': 'count_Br count_C count_Cl count_F count_H count_I count_N count_O count_P count_S '
                   'num_hydrogens num_heteroatoms formal_charge count_sp count_sp2 count_sp3',
    'topology': 'density mean_degree max_degree num_components cyclomatic_number diameter mean_shortest_path '
                'mean_clustering num_triangles num_rings num_aromatic_rings num_aromatic_atoms '
                'num_rotatable_bonds fraction_csp3',
    'chemistry': 'crippen_logp crippen_mr tpsa labute_asa num_hbond_donors num_hbond_acceptors',
}.items():
    for _name in _names.split():
        KINDS[_name] = _kind


def kind_of(name: str) -> str:
    return KINDS.get(name, 'other')


def log(message: str = '') -> None:
    print(message, flush=True)


def make_model(kind: str, seed: int) -> TransformedTargetRegressor:
    """
    The pipeline a ``GlobalBaseline(scale=True)`` builds around its regressor: standardised properties and
    standardised target.
    """
    if kind == 'ridge':
        regressor = Ridge(**RIDGE_KWARGS)
    else:
        regressor = MLPRegressor(**{**MLP_KWARGS, 'random_state': seed})
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), regressor),
        transformer=StandardScaler(),
    )


def score(kind: str, seed: int, x_train, y_train, x_val, y_val) -> dict:
    """
    Fits one regressor on the training split and scores it on both splits. ``std_ratio`` is the standard
    deviation of the validation residuals over that of the training residuals, the overfitting check of
    ``GlobalBaseline`` (it warns above 1.3).
    """
    model = make_model(kind, seed)
    model.fit(x_train, y_train)
    pred_train, pred_val = model.predict(x_train), model.predict(x_val)
    std_train = max(float(np.std(y_train - pred_train)), 1e-12)
    return {
        'r2_val': float(r2_score(y_val, pred_val)),
        'r2_train': float(r2_score(y_train, pred_train)),
        'std_ratio': float(np.std(y_val - pred_val) / std_train),
    }


def load_graphs(path: str, smiles_column: str, target_column: str, processing, max_rows: int, seed: int):
    """
    Reads the CSV like ``train_model.py`` (``processing.process`` for the value, a float for the target) and drops
    the rows that fail, with a count. Returns the graphs and the counts.
    """
    with open(path, newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        missing = [c for c in (smiles_column, target_column) if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f'column(s) {missing} not in the CSV, which has {reader.fieldnames}')
        rows = list(reader)

    if len(rows) > max_rows:
        rng = np.random.default_rng(seed)
        rows = [rows[i] for i in sorted(rng.choice(len(rows), size=max_rows, replace=False))]
        log(f'using a random subsample of {max_rows} rows (--max-rows); seed {seed}')

    graphs, bad_target, bad_smiles = [], 0, 0
    for row in rows:
        try:
            target = float(row[target_column])
        except (TypeError, ValueError):
            bad_target += 1
            continue
        if not np.isfinite(target):
            bad_target += 1
            continue
        try:
            graph = processing.process(row[smiles_column])
        except Exception:
            bad_smiles += 1
            continue
        graph['graph_labels'] = np.array([target])
        graphs.append(graph)
    return graphs, {'rows': len(rows), 'blank_or_non_numeric_target': bad_target, 'unparseable_smiles': bad_smiles}


def compute_properties(processing, graphs, names: t.List[str]) -> t.Tuple[np.ndarray, t.List[str]]:
    """
    The matrix of all properties ``names`` for ``graphs``. A property that fails or is not finite for any graph is
    dropped (and reported), so one broken property cannot sink the screening.
    """
    values = np.full((len(graphs), len(names)), np.nan)
    started = time.time()
    for i, graph in enumerate(graphs):
        try:
            values[i] = processing.global_properties(graph, names)
        except Exception:
            for j, name in enumerate(names):
                try:
                    values[i, j] = processing.global_properties(graph, [name])[0]
                except Exception:
                    pass
        if (i + 1) % 5000 == 0:
            log(f'  properties: {i + 1}/{len(graphs)} graphs ({time.time() - started:.0f}s)')
    return values, [n for j, n in enumerate(names) if not np.isfinite(values[:, j]).all()]


def greedy_set(x_train, y_train, names: t.List[str], max_size: int, seed: int) -> t.List[dict]:
    """
    Greedy forward selection with ridge regression on 3-fold cross-validated R2 of the training split, so the
    selection never sees the validation split. Returns the steps (property, cross-validated R2 after adding it).
    """
    folds = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(x_train))

    def cv_r2(columns: t.List[int]) -> float:
        scores = []
        for train_idx, test_idx in folds:
            model = make_model('ridge', seed)
            model.fit(x_train[train_idx][:, columns], y_train[train_idx])
            scores.append(r2_score(y_train[test_idx], model.predict(x_train[test_idx][:, columns])))
        return float(np.mean(scores))

    chosen: t.List[int] = []
    steps: t.List[dict] = []
    best = 0.0
    while len(chosen) < max_size:
        candidates = [(cv_r2(chosen + [j]), j) for j in range(len(names)) if j not in chosen]
        if not candidates:
            break
        value, j = max(candidates)
        if value - best < GREEDY_MIN_GAIN:
            break
        chosen.append(j)
        steps.append({'property': names[j], 'cv_r2': value, 'gain': value - best})
        best = value
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--csv', required=True, help='the CSV file of the dataset')
    parser.add_argument('--smiles-column', default='smiles')
    parser.add_argument('--target-column', required=True)
    parser.add_argument('--max-rows', type=int, default=20000,
                        help='screen a random subsample of at most this many rows (default 20000)')
    parser.add_argument('--val-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--properties', default=None,
                        help='comma separated property names to screen; default is the whole catalogue')
    parser.add_argument('--top', type=int, default=15, help='rows of the ranking to print (default 15)')
    parser.add_argument('--max-set-size', type=int, default=3,
                        help='largest suggested set (default 3: a baseline is meant to be a simple model of a '
                             'few global values)')
    parser.add_argument('--greedy-over', choices=['structural', 'all'], default='structural',
                        help='which properties the suggested set is chosen from: "structural" (size, composition, '
                             'topology; the default) or "all", including the chemistry-like ones')
    parser.add_argument('--threads', type=int, default=4,
                        help='limit of BLAS/OpenMP threads (default 4), so the screening does not take a whole node')
    parser.add_argument('--portable', action=argparse.BooleanOptionalAction, default=True,
                        help='use the portable feature set processing like the experiment default')
    parser.add_argument('--out', default=None, help='write the full result as JSON to this path')
    args = parser.parse_args()

    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=max(1, args.threads))

    # == setup ==
    try:
        if args.portable:
            from graph_attention_student.torch.export.portable_processing import PortableMoleculeProcessing
            processing = PortableMoleculeProcessing()
        else:
            from visual_graph_datasets.processing.molecules import MoleculeProcessing
            processing = MoleculeProcessing()
        catalogue = processing.list_global_properties()
        from graph_attention_student.torch.baseline import GlobalBaseline
    except (ImportError, AttributeError) as exc:
        sys.exit(f'a baseline needs visual_graph_datasets >= 0.18 (the catalogue of global properties) and '
                 f'graph_attention_student with GlobalBaseline: {exc}')

    names = args.properties.split(',') if args.properties else list(catalogue)
    unknown = [n for n in names if n not in catalogue]
    if unknown:
        sys.exit(f'unknown properties {unknown}; the catalogue is {sorted(catalogue)}')

    # == data ==
    log(f'reading {args.csv}')
    graphs, counts = load_graphs(args.csv, args.smiles_column, args.target_column, processing, args.max_rows, args.seed)
    log(f'{len(graphs)} usable molecules of {counts["rows"]} rows '
        f'({counts["unparseable_smiles"]} unparseable SMILES, {counts["blank_or_non_numeric_target"]} blank or '
        f'non-numeric targets dropped)')
    if len(graphs) < 200:
        sys.exit('fewer than 200 usable molecules: too few to screen')

    y = np.array([float(g['graph_labels'][0]) for g in graphs])
    distinct = np.unique(y)
    if len(distinct) <= 10 and np.allclose(distinct, np.round(distinct)):
        log(f'\n!! the target has only {len(distinct)} distinct integer values {distinct.tolist()}: this looks like a '
            f'classification task. A global baseline is not supported for classification, so there is nothing to '
            f'screen for. Stopping.')
        sys.exit(2)

    log(f'computing {len(names)} global properties...')
    x_all, dropped = compute_properties(processing, graphs, names)
    if dropped:
        log(f'dropped (failed or not finite for some molecule): {dropped}')
    keep = [j for j, n in enumerate(names) if n not in dropped]
    names = [names[j] for j in keep]
    x_all = x_all[:, keep]

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(graphs))
    n_val = int(round(len(graphs) * args.val_fraction))
    val_idx, train_idx = order[:n_val], order[n_val:]
    x_train, x_val = x_all[train_idx], x_all[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    constant = [n for j, n in enumerate(names) if np.std(x_train[:, j]) == 0]
    if constant:
        log(f'dropped (constant on this dataset): {constant}')
        keep = [j for j, n in enumerate(names) if n not in constant]
        names = [names[j] for j in keep]
        x_train, x_val = x_train[:, keep], x_val[:, keep]

    log(f'train {len(train_idx)}, validation {len(val_idx)}; target mean {y.mean():.3f}, std {y.std():.3f}')

    # == each property alone ==
    log('\nscreening each property alone...')
    singles = []
    for j, name in enumerate(names):
        entry = {'property': name, 'kind': kind_of(name), 'description': catalogue[name]}
        for kind in ('ridge', 'mlp'):
            entry[kind] = score(kind, args.seed, x_train[:, [j]], y_train, x_val[:, [j]], y_val)
        singles.append(entry)
    singles.sort(key=lambda e: -max(e['ridge']['r2_val'], e['mlp']['r2_val']))

    # == all together, and a small greedy set ==
    everything = {kind: score(kind, args.seed, x_train, y_train, x_val, y_val) for kind in ('ridge', 'mlp')}
    pool = [j for j, n in enumerate(names) if args.greedy_over == 'all' or kind_of(n) != 'chemistry']
    pool_names = [names[j] for j in pool]
    structural = ({kind: score(kind, args.seed, x_train[:, pool], y_train, x_val[:, pool], y_val)
                   for kind in ('ridge', 'mlp')} if args.greedy_over == 'structural' and len(pool) < len(names)
                  else None)
    steps = greedy_set(x_train[:, pool], y_train, pool_names, args.max_set_size, args.seed)
    chosen = [s['property'] for s in steps]
    chosen_cols = [names.index(n) for n in chosen]
    set_scores = ({kind: score(kind, args.seed, x_train[:, chosen_cols], y_train, x_val[:, chosen_cols], y_val)
                   for kind in ('ridge', 'mlp')} if chosen else None)

    # == report ==
    log('\n## Each global property alone, ranked by validation R2')
    log('| rank | property | kind | R2 ridge | R2 mlp | what it is |')
    log('|---:|---|---|---:|---:|---|')
    for rank, entry in enumerate(singles[:args.top], start=1):
        log(f'| {rank} | `{entry["property"]}` | {entry["kind"]} | {entry["ridge"]["r2_val"]:.3f} | '
            f'{entry["mlp"]["r2_val"]:.3f} | {entry["description"]} |')
    log(f'(ridge: linear; mlp: small regularised network, so the gap between them is the nonlinearity; '
        f'{max(0, len(singles) - args.top)} more properties not shown)')

    chemistry_hits = [e for e in singles if e['kind'] == 'chemistry'
                      and max(e['ridge']['r2_val'], e['mlp']['r2_val']) >= NEGLIGIBLE_R2]
    if chemistry_hits and args.greedy_over == 'structural':
        log('\nNote: ' + ', '.join(f'`{e["property"]}`' for e in chemistry_hits) + ' are chemistry-like: they weigh '
            'every atom by its chemical environment, so they are sums of local group contributions. A high R2 here '
            'means the structure explains the target through those groups, which is what the explanations are '
            'meant to show, not a global confound. They are left out of the suggested set below; use them only if '
            'the user wants effects beyond them (--greedy-over all).')

    log('\n## All properties together (the most the catalogue can explain)')
    for kind in ('ridge', 'mlp'):
        s = everything[kind]
        log(f'  {kind:5s} R2 val {s["r2_val"]:.3f}  (train {s["r2_train"]:.3f}, residual std ratio {s["std_ratio"]:.2f})')
    if structural is not None:
        log('  without the chemistry-like properties (size, composition, topology only):')
        for kind in ('ridge', 'mlp'):
            s = structural[kind]
            log(f'  {kind:5s} R2 val {s["r2_val"]:.3f}  (train {s["r2_train"]:.3f}, residual std ratio {s["std_ratio"]:.2f})')

    suggestion = None
    if chosen:
        log(f'\n## A small set, chosen greedily on cross-validation of the training split '
            f'({"all properties" if args.greedy_over == "all" else "size, composition and topology only"})')
        for s in steps:
            log(f'  + {s["property"]:24s} CV R2 {s["cv_r2"]:.3f}  (+{s["gain"]:.3f})')
        for kind in ('ridge', 'mlp'):
            s = set_scores[kind]
            log(f'  {kind:5s} R2 val {s["r2_val"]:.3f}  (train {s["r2_train"]:.3f}, residual std ratio {s["std_ratio"]:.2f})')

        use_mlp = set_scores['mlp']['r2_val'] - set_scores['ridge']['r2_val'] > MLP_GAIN_FOR_SUGGESTION
        if use_mlp:
            suggestion = {'properties': chosen, 'regressor': 'sklearn.neural_network.MLPRegressor',
                          'regressor_kwargs': MLP_KWARGS}
        else:
            suggestion = {'properties': chosen, 'regressor': 'sklearn.linear_model.Ridge',
                          'regressor_kwargs': RIDGE_KWARGS}
        r2_suggested = set_scores['mlp' if use_mlp else 'ridge']['r2_val']

        # The real code path: the same GlobalBaseline the training run builds from this BASELINE dict.
        baseline = GlobalBaseline.from_spec(suggestion, processing)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter('always')
            fit_report = baseline.fit([graphs[i] for i in train_idx], [graphs[i] for i in val_idx])
        log(f'\n## The suggestion, fitted through GlobalBaseline (the code the training run uses)')
        log(f'  R2 train {fit_report["train"]["r2"]:.3f}, val {fit_report["val"]["r2"]:.3f}; residual std '
            f'train {fit_report["train"]["residual_std"]:.3f}, val {fit_report["val"]["residual_std"]:.3f} '
            f'(target std {fit_report["val"]["target_std"]:.3f})')
        for warning in fit_report['warnings']:
            log(f'  ! {warning}')
        log('\nBASELINE = ' + json.dumps(suggestion, indent=4).replace('true', 'True').replace('false', 'False'))
        log(f'\nA model trained with this baseline learns the remaining {100 * (1 - r2_suggested):.0f}% of the '
            f'variance of the target.')
    else:
        r2_suggested = None
        log(f'\nNo property raised the cross-validated R2 by {GREEDY_MIN_GAIN}: nothing worth taking out '
            f'(all properties together reach R2 {everything["ridge"]["r2_val"]:.3f}).')

    best_all = max(everything['ridge']['r2_val'], everything['mlp']['r2_val'])
    if best_all < NEGLIGIBLE_R2:
        log(f'\nAll global properties together explain R2 {best_all:.3f} of the target: no global confound among '
            f'these candidates.')

    if args.out:
        result = {
            'csv': args.csv, 'smiles_column': args.smiles_column, 'target_column': args.target_column,
            'counts': counts, 'n_used': len(graphs), 'n_train': int(len(train_idx)), 'n_val': int(len(val_idx)),
            'seed': args.seed, 'target_mean': float(y.mean()), 'target_std': float(y.std()),
            'singles': singles, 'all_together': everything, 'structural_together': structural,
            'greedy_over': args.greedy_over, 'greedy_steps': steps,
            'greedy_set_scores': set_scores, 'suggestion': suggestion, 'r2_suggested': r2_suggested,
            'dropped': {'failed': dropped, 'constant': constant},
        }
        with open(args.out, 'w', encoding='utf-8') as file:
            json.dump(result, file, indent=2)
        log(f'\nfull result written to {args.out}')


if __name__ == '__main__':
    main()
