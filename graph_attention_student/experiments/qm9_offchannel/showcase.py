"""
QM9 polarizability: data for the comparison page.

    PYTHONPATH=<worktree> python showcase.py run [run ...]

Selects 40 test molecules by composition only (fixed seed, no model output involved) and writes showcase.json:
per molecule the 2D depiction, alpha, the baseline, the residual, the groups it carries with the sign of their
effect on the residual alpha (evaluate.py: groups with |effect| >= RULE_EFFECT; an atom in several takes the
larger effect), and per run the prediction of its own target and the node importances of both channels.
"""
import json
import pathlib
import random
import sys

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor

from graph_attention_student.torch.megan import Megan

import evaluate

RDLogger.DisableLog('rdApp.*')
PATH = pathlib.Path(__file__).parent.absolute()
SEED = 3
SELECT = [  # (key, label, how many, SMARTS test)
    ('alkyne', 'Triple bond', 5, '[$(C#C),$(C#N)]'),
    ('arom', 'Aromatic', 6, '[a]'),
    ('small', 'Small ring', 8, '[$([r3]),$([r4])]'),
    ('dbl', 'C=C or C=O', 7, '[$([CX3]=[CX3]),$([CX3]=[OX1])]'),
    ('hetero', 'Single bonds with N or O', 9, '[#7,#8]'),
    ('plain', 'Hydrocarbon, single bonds', 5, '[#6]'),
]
EFFECTS = None


def main() -> None:
    runs = sys.argv[1:]
    assert runs, 'name at least one run'
    all_data = evaluate.load_all()
    patterns = {k: Chem.MolFromSmarts(v) for k, v in evaluate.GROUPS.items()}
    train = {k: [] for k in evaluate.GROUPS}; train_res = []
    test = []
    for index, data in all_data['records']:
        mol = Chem.MolFromSmiles(data['smiles'])
        if index in all_data['test']:
            test.append((index, data, mol))
        else:
            train_res.append(data['graph']['graph_labels'][1])
            for k, p in patterns.items():
                train[k].append(mol.HasSubstructMatch(p))
    res = np.array(train_res)
    effects = {}
    for k in evaluate.GROUPS:
        has = np.array(train[k])
        if has.sum() > 50:
            effects[k] = float(res[has].mean() - res[~has].mean())
    strong = {k: v for k, v in effects.items() if abs(v) >= evaluate.RULE_EFFECT}
    rng = random.Random(SEED)
    taken, chosen = set(), []
    for key, label, count, smarts in SELECT:
        pat = Chem.MolFromSmarts(smarts)
        if key == 'plain':
            pool = [i for i, (_, _, m) in enumerate(test) if m.HasSubstructMatch(pat) and not any(a.GetSymbol() != 'C' for a in m.GetAtoms())
                    and not m.HasSubstructMatch(Chem.MolFromSmarts('[$([r3]),$([r4]),$(C=C),$(C#C)]')) and i not in taken]
        elif key == 'hetero':
            excl = Chem.MolFromSmarts('[$([r3]),$([r4]),$(C=C),$(C#C),$(C#N),$(C=O),a]')
            pool = [i for i, (_, _, m) in enumerate(test) if m.HasSubstructMatch(pat) and not m.HasSubstructMatch(excl) and i not in taken]
        else:
            pool = [i for i, (_, _, m) in enumerate(test) if m.HasSubstructMatch(pat) and i not in taken]
        print(f'{key}: {len(pool)} candidates, {min(count, len(pool))} drawn')
        picks = rng.sample(pool, min(count, len(pool))); taken.update(picks)
        chosen += [(i, key, label) for i in picks]

    records, graphs = [], []
    for i, key, label in chosen:
        index, data, mol = test[i]
        alpha, residual, baseline = data['graph']['graph_labels']
        rule = np.zeros(mol.GetNumAtoms(), dtype=int); weight = np.zeros(mol.GetNumAtoms()); names = []
        for k, effect in strong.items():
            hit = False
            for match in mol.GetSubstructMatches(patterns[k]):
                for a in match:
                    if abs(effect) > weight[a]:
                        weight[a] = abs(effect); rule[a] = 1 if effect > 0 else -1
                hit = True
            if hit:
                names.append((k, 1 if effect > 0 else -1))
        rdDepictor.SetPreferCoordGen(True); rdDepictor.Compute2DCoords(mol)
        conf = mol.GetConformer()
        g = data['graph']
        graphs.append({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')})
        records.append({
            'index': index, 'smiles': data['smiles'], 'group': key, 'group_label': label,
            'alpha': round(float(alpha), 3), 'baseline': round(float(baseline), 3), 'residual': round(float(residual), 3),
            'heavy_atoms': mol.GetNumAtoms(), 'rules': names,
            'atoms': [{'symbol': a.GetSymbol(), 'charge': a.GetFormalCharge(),
                       'x': round(float(conf.GetAtomPosition(a.GetIdx()).x), 3), 'y': round(-float(conf.GetAtomPosition(a.GetIdx()).y), 3),
                       'rule': int(rule[a.GetIdx()])} for a in mol.GetAtoms()],
            'bonds': [{'a': b.GetBeginAtomIdx(), 'b': b.GetEndAtomIdx(),
                       'order': 1.5 if b.GetIsAromatic() else float(b.GetBondTypeAsDouble())} for b in mol.GetBonds()],
            'models': {},
        })
    for run in runs:
        model = Megan.load(str(evaluate.run_folder(run) / 'model.ckpt')); model.eval()
        for record, info in zip(records, model.forward_graphs(graphs)):
            pred = float(np.asarray(info['graph_output']).reshape(-1)[0])
            record['models'][run] = {'pred': round(pred, 3), 'alpha_pred': round(pred + (record['baseline'] if run.startswith(('r', 'env', 'hyb')) else 0.0), 3),
                                     'importance': np.round(np.asarray(info['node_importance']), 3).tolist()}
        print(f'collected {run}')
    with open(PATH / 'showcase.json', 'w') as file:
        file.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in records) + '\n]\n')
    print(f'wrote {len(records)} molecules;', {key: sum(r['group'] == key for r in records) for key, *_ in SELECT})
    print('rule groups (effect on the residual alpha):', {k: round(v, 2) for k, v in strong.items()})


if __name__ == '__main__':
    main()
