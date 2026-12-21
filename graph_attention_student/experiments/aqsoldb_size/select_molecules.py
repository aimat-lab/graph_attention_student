"""
Pick the showcase molecules for the explanation comparison of the three AqSolDB size models.

Chosen BEFORE any model output was looked at, from the TEST split only (no model saw them), to be as
different as possible in three respects at once:

- scaffold: every molecule has a different Murcko scaffold (at most three acyclic ones),
- size: heavy-atom counts are spread evenly over four size bins (the molecules per bin are equal),
- motif: within a size bin molecules are picked greedily so that their functional-group profiles
  (RDKit fr_* counts, binarised) and Morgan fingerprints are far from the ones already picked.

    python select_molecules.py        # writes data/showcase_molecules.json
"""
import json
import pathlib

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Fragments
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
NUM_TOTAL = 40
NUM_BINS = 4
# Acyclic molecules all share the empty scaffold, so only a few of them are admitted.
MAX_ACYCLIC = 3

FR_NAMES = [n for n in dir(Fragments) if n.startswith('fr_')]


def main() -> None:
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    with open(DATA_PATH / 'split.json') as file:
        test = json.load(file)['test']
    df = df.loc[test].copy()

    mols = [Chem.MolFromSmiles(s) for s in df.smiles]
    df['heavy_atoms'] = [m.GetNumAtoms() for m in mols]
    df['scaffold'] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
    fgs = np.array([[int(getattr(Fragments, n)(m) > 0) for n in FR_NAMES] for m in mols])
    fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols]

    # size bins with equal numbers of test molecules; very large ones stay in the top bin
    df['size_bin'] = pd.qcut(df.heavy_atoms, NUM_BINS, labels=False, duplicates='drop')
    per_bin = NUM_TOTAL // NUM_BINS
    positions = {idx: p for p, idx in enumerate(df.index)}

    def distance(i: int, j: int) -> float:
        fg_i, fg_j = fgs[i], fgs[j]
        union = np.logical_or(fg_i, fg_j).sum()
        d_fg = 1.0 - (np.logical_and(fg_i, fg_j).sum() / union if union else 1.0)
        d_fp = 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
        return 0.5 * d_fg + 0.5 * d_fp

    chosen, used_scaffolds, num_acyclic = [], set(), 0
    for b in range(df.size_bin.nunique()):
        pool = [idx for idx in df.index[df.size_bin == b]]
        picked = []
        # seed: the molecule with the rarest functional-group profile in the bin
        rarity = {idx: fgs[positions[idx]].dot(1.0 / (1 + fgs[[positions[k] for k in pool]].sum(0)))
                  for idx in pool}
        while len(picked) < per_bin:
            best, best_score = None, -1.0
            for idx in pool:
                scaffold = df.scaffold[idx]
                if idx in picked:
                    continue
                if scaffold == '':
                    if num_acyclic >= MAX_ACYCLIC:
                        continue
                elif scaffold in used_scaffolds:
                    continue
                reference = chosen + picked
                if not reference:
                    score = rarity[idx]
                else:
                    score = min(distance(positions[idx], positions[k]) for k in reference)
                if score > best_score:
                    best, best_score = idx, score
            picked.append(best)
            if df.scaffold[best] == '':
                num_acyclic += 1
            else:
                used_scaffolds.add(df.scaffold[best])
        chosen += picked

    out = df.loc[chosen]
    records = []
    for idx, row in out.iterrows():
        groups = [n[3:] for n, flag in zip(FR_NAMES, fgs[positions[idx]]) if flag]
        records.append({
            'index': int(idx), 'smiles': row.smiles, 'logs': float(row.logs), 'vx': float(row.vx),
            'heavy_atoms': int(row.heavy_atoms), 'size_bin': int(row.size_bin),
            'scaffold': row.scaffold, 'groups': groups,
        })
    with open(DATA_PATH / 'showcase_molecules.json', 'w') as file:
        json.dump(records, file, indent=1)

    print(f'{len(records)} molecules, {len(set(r["scaffold"] for r in records))} distinct scaffolds')
    for b in range(NUM_BINS):
        sub = [r for r in records if r['size_bin'] == b]
        print(f'bin {b}: {len(sub)} molecules, heavy atoms {min(r["heavy_atoms"] for r in sub)}'
              f'-{max(r["heavy_atoms"] for r in sub)}, logS {min(r["logs"] for r in sub):.1f}'
              f'..{max(r["logs"] for r in sub):.1f}')
    for r in records:
        print(f'{r["index"]:5d} {r["heavy_atoms"]:3d} {r["logs"]:6.2f}  {r["smiles"][:60]:60s} {",".join(r["groups"][:5])}')


if __name__ == '__main__':
    main()
