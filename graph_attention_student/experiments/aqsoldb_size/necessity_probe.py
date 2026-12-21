"""
Step 0 of the necessity-term idea: apply the signed patch-deletion test post hoc to trained models.

    PYTHONPATH=<worktree> python necessity_probe.py [--n_val 250] [--draws 10] [--tau 0.1]

For every atom i of a molecule the patch P_i = {i} + its bonded neighbours is replaced by random rows of
the node feature pool (the atoms of all evaluated molecules, as RDT draws from the batch's own atoms),
and d_i = f(x) - mean over draws of f(x with P_i randomised) is the signed effect of deleting the patch
on the model's own output. An atom marked in the positive channel (importance >= 0.5 and larger than the
negative one) passes if d_i >= delta, one marked in the negative channel passes if d_i <= -delta, with
delta = tau * std of the model's own training target. The same random draws are used for every model.

Aggregates use a random sample of VALIDATION molecules; the 40 showcase molecules (test split) are only
used for the per-atom listing of the atoms the residual model marked oddly.
"""
import json
import argparse
import pathlib

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

ARMS = {'normal': 'logs', 'residual': 'residual'}
SEEDS = [42, 43, 44]
CLASSES = ['hetero', 'C_aliphatic_nonpolar', 'C_aromatic', 'C_next_to_hetero']


def atom_class(atom) -> str:
    if atom.GetSymbol() not in ('C', 'H'):
        return 'hetero'
    if atom.GetIsAromatic():
        return 'C_aromatic'
    if all(n.GetSymbol() in ('C', 'H') for n in atom.GetNeighbors()):
        return 'C_aliphatic_nonpolar'
    return 'C_next_to_hetero'


def run_dir(arm: str, seed: int) -> pathlib.Path:
    return RESULTS / (f'train_model__megan__aqsoldb_size__{arm}' + ('' if seed == 42 else f'__s{seed}')) / 'debug'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_val', type=int, default=250)
    parser.add_argument('--draws', type=int, default=10)
    parser.add_argument('--tau', type=float, default=0.1)
    args = parser.parse_args()

    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    showcase = [r['index'] for r in json.load(open(DATA_PATH / 'showcase_molecules.json'))]
    rng = np.random.default_rng(0)
    val_sample = sorted(rng.choice(split['val'], size=args.n_val, replace=False).tolist()) if args.n_val else []
    ids = showcase + val_sample
    is_val = np.array([False] * len(showcase) + [True] * len(val_sample))

    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    mols = [Chem.MolFromSmiles(df.smiles[i]) for i in ids]
    graphs = [processing.process(df.smiles[i]) for i in ids]
    pool = np.concatenate([g['node_attributes'] for g in graphs], axis=0)

    # the perturbed graphs are built once and shared by every model
    perturbed, meta = [], []
    for gi, (g, mol) in enumerate(zip(graphs, mols)):
        for i, atom in enumerate(mol.GetAtoms()):
            patch = [i] + [n.GetIdx() for n in atom.GetNeighbors()]
            for _ in range(args.draws):
                x = g['node_attributes'].copy()
                x[patch] = pool[rng.integers(len(pool), size=len(patch))]
                perturbed.append({**g, 'node_attributes': x})
                meta.append((gi, i))
    meta = np.array(meta)
    print(f'{len(ids)} molecules, {sum(len(g["node_indices"]) for g in graphs)} atoms, {len(perturbed)} perturbed graphs')

    classes = [[atom_class(a) for a in mol.GetAtoms()] for mol in mols]
    train = df.loc[split['train']]
    results = {}
    for arm, column in ARMS.items():
        delta = args.tau * float(train[column].std())
        for seed in SEEDS:
            model = Megan.load(str(run_dir(arm, seed) / 'model.ckpt'))
            model.eval()
            base = np.asarray(model.predict_graphs(graphs))[:, 0]
            infos = model.forward_graphs(graphs)
            imp = [np.asarray(i['node_importance']) for i in infos]
            out = np.asarray(model.predict_graphs(perturbed))[:, 0]

            # the perturbed graphs are ordered molecule, atom, draw, so the mean over draws is a reshape
            mean_out = out.reshape(-1, args.draws).mean(axis=1)
            sizes = [len(g['node_indices']) for g in graphs]
            offsets = np.concatenate([[0], np.cumsum(sizes)])
            d = [base[gi] - mean_out[offsets[gi]:offsets[gi + 1]] for gi in range(len(graphs))]
            results[(arm, seed)] = {'imp': imp, 'd': d, 'delta': delta}
            print(f'done {arm} seed {seed} (delta {delta:.3f})')

    def marked(imp):
        pos = (imp[:, 1] >= 0.5) & (imp[:, 1] >= imp[:, 0])
        neg = (imp[:, 0] >= 0.5) & (imp[:, 0] > imp[:, 1])
        return pos, neg

    summary = {}
    print(f'\n== aggregate over {len(val_sample)} validation molecules, tau {args.tau}')
    print('arm      class                   atoms | marked pos: share, pass | marked neg: share, pass')
    for arm in ARMS:
        for cls in CLASSES + ['ALL']:
            counts = np.zeros(6)  # atoms, pos, pos pass, neg, neg pass (+ spare)
            for seed in SEEDS:
                R = results[(arm, seed)]
                for gi in np.where(is_val)[0]:
                    pos, neg = marked(R['imp'][gi])
                    in_cls = np.array([cls == 'ALL' or c == cls for c in classes[gi]])
                    counts[0] += in_cls.sum()
                    counts[1] += (pos & in_cls).sum(); counts[2] += (pos & in_cls & (R['d'][gi] >= R['delta'])).sum()
                    counts[3] += (neg & in_cls).sum(); counts[4] += (neg & in_cls & (R['d'][gi] <= -R['delta'])).sum()
            row = dict(atoms=int(counts[0]), pos_share=counts[1] / counts[0], pos_pass=counts[2] / max(counts[1], 1),
                       neg_share=counts[3] / counts[0], neg_pass=counts[4] / max(counts[3], 1))
            summary[f'{arm}/{cls}'] = row
            print(f'{arm:9s}{cls:22s}{row["atoms"]:7d} | {row["pos_share"]:.2f}  {row["pos_pass"]:.2f}       | {row["neg_share"]:.2f}  {row["neg_pass"]:.2f}')

    print('\n== sensitivity of the pass rate over all marked atoms to tau (validation molecules)')
    for arm in ARMS:
        line = []
        for tau in (0.0, 0.05, 0.1, 0.2, 0.4):
            ok = tot = 0
            for seed in SEEDS:
                R = results[(arm, seed)]
                dl = tau * float(train[ARMS[arm]].std())
                for gi in np.where(is_val)[0]:
                    pos, neg = marked(R['imp'][gi])
                    ok += (pos & (R['d'][gi] >= dl)).sum() + (neg & (R['d'][gi] <= -dl)).sum(); tot += pos.sum() + neg.sum()
            line.append(f'tau {tau}: {ok / tot:.2f}')
        print(f'{arm:9s}' + '  '.join(line))

    print('\n== the atoms the residual model (seed 42) marked red although non-polar, on the showcase molecules')
    cases = {4781: ('t-butyl', '[CX4]([CH3])([CH3])[CH3]'), 2473: ('cyclohexyl CH2', '[CH2;R]'),
             3024: ('triazine ring', '[$([c,n]1[c,n][c,n][c,n][c,n][c,n]1)]'), 6759: ('benzoate ring', 'c1ccc(cc1)C(=O)O')}
    for idx, (label, sma) in cases.items():
        gi = ids.index(idx)
        atoms = sorted({i for m in mols[gi].GetSubstructMatches(Chem.MolFromSmarts(sma)) for i in m
                        if label != 'benzoate ring' or mols[gi].GetAtomWithIdx(i).GetIsAromatic()})
        for seed in SEEDS:
            R = results[('residual', seed)]
            pos, neg = marked(R['imp'][gi])
            red = [i for i in atoms if pos[i]]
            passed = [i for i in red if R['d'][gi][i] >= R['delta']]
            ds = ' '.join(f'{R["d"][gi][i]:+.2f}' for i in red)
            print(f'{idx} {label:15s} seed {seed}: {len(red)}/{len(atoms)} atoms red, {len(passed)} pass | d of the red atoms: {ds}  (delta {R["delta"]:.2f})')

    with open(DATA_PATH / 'necessity_probe.json', 'w') as file:
        json.dump({'tau': args.tau, 'draws': args.draws, 'n_val': args.n_val, 'summary': summary}, file, indent=1)


if __name__ == '__main__':
    main()
