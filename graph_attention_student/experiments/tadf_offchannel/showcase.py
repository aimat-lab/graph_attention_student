"""
TADF: data for the page that shows the explanations of several runs on the same molecules.

    PYTHONPATH=<worktree> python showcase.py run [run ...]

Selects test molecules by composition only (fixed seed, no model output involved): donor and acceptor, donor
only, acceptor only, neither, and molecules carrying a conjugated bridge, an aryl carbonyl or an ortho
substituent at a donor bond, among molecules of MIN_ATOMS to MAX_ATOMS heavy atoms so that the drawings stay
readable. Writes showcase.json: per molecule the 2D depiction (atoms, bonds), dEST, the composition, the atoms
of each literature rule with the expected direction (-1 lowers the gap, +1 raises it) and, per run, the
predicted dEST and the node importances of both channels (0 = lowers the gap, 1 = raises it).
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
SEED = 5
MIN_ATOMS, MAX_ATOMS = 20, 56
ACCEPTORS = ['C#N', 'c1ncncn1', 'S(=O)(=O)', 'c[CX3](=O)c', '[$(c1ncccn1),$(c1cnccn1)]', 'c1nnco1']
# (key, label, how many)
STRATA = [
    ('bridge', 'Conjugated bridge', 4),
    ('carbonyl', 'Aryl carbonyl', 3),
    ('twist', 'Twisted donor bond', 3),
    ('da', 'Donor and acceptor', 10),
    ('donor', 'Donor only', 8),
    ('acceptor', 'Acceptor only', 6),
    ('neither', 'Neither', 6),
]
RULE_SIGN = {name: (-1 if expected == 'blue' else 1) for name, (_, expected, _) in evaluate.RULES.items()}
RULE_LABEL = {
    'donor N': 'donor nitrogen', 'carbazole': 'carbazole', 'phenoxazine / phenothiazine / acridan': 'phenoxazine-type donor',
    'ortho substituent at a donor bond': 'ortho group at donor bond', 'aryl carbonyl': 'aryl carbonyl',
    'conjugated bridge': 'conjugated bridge', 'bridge double / triple bond': 'conjugated bridge',
}


def main() -> None:
    runs = sys.argv[1:]
    assert runs, 'name at least one run'
    data = evaluate.load_test()
    acceptors = [Chem.MolFromSmarts(s) for s in ACCEPTORS]
    has_acc = np.array([any(m.HasSubstructMatch(p) for p in acceptors) for m in data['mols']])
    has_don = data['has_donor']
    rules = data['rules']
    size_ok = np.array([MIN_ATOMS <= m.GetNumAtoms() <= MAX_ATOMS for m in data['mols']])
    tests = {
        'bridge': lambda i: rules['bridge double / triple bond'][i].any(),
        'carbonyl': lambda i: rules['aryl carbonyl'][i].any(),
        'twist': lambda i: rules['ortho substituent at a donor bond'][i].any(),
        'da': lambda i: has_don[i] and has_acc[i],
        'donor': lambda i: has_don[i] and not has_acc[i],
        'acceptor': lambda i: has_acc[i] and not has_don[i],
        'neither': lambda i: not has_don[i] and not has_acc[i],
    }
    rng = random.Random(SEED)
    taken, chosen = set(), []
    for key, label, count in STRATA:
        pool = [i for i in range(len(data['y'])) if size_ok[i] and i not in taken and tests[key](i)]
        picks = rng.sample(pool, count)
        taken.update(picks)
        chosen += [(i, key, label) for i in picks]

    records = []
    for i, key, label in chosen:
        mol = Chem.Mol(data['mols'][i])
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol)
        conf = mol.GetConformer()
        rule = np.zeros(mol.GetNumAtoms(), dtype=int)
        names = []
        for name, masks in rules.items():
            if masks[i].any():
                rule[masks[i]] = RULE_SIGN[name]
                if RULE_LABEL[name] not in names:
                    names.append(RULE_LABEL[name])
        records.append({
            'index': int(data['indices'][i]), 'smiles': Chem.MolToSmiles(data['mols'][i]), 'group': key, 'group_label': label,
            'dest': round(float(data['y'][i]), 4), 'heavy_atoms': mol.GetNumAtoms(),
            'donor': bool(has_don[i]), 'acceptor': bool(has_acc[i]), 'rules': names,
            'atoms': [{'symbol': a.GetSymbol(), 'charge': a.GetFormalCharge(),
                       'x': round(float(conf.GetAtomPosition(a.GetIdx()).x), 3), 'y': round(-float(conf.GetAtomPosition(a.GetIdx()).y), 3),
                       'rule': int(rule[a.GetIdx()])} for a in mol.GetAtoms()],
            'bonds': [{'a': b.GetBeginAtomIdx(), 'b': b.GetEndAtomIdx(),
                       'order': 1.5 if b.GetIsAromatic() else float(b.GetBondTypeAsDouble())} for b in mol.GetBonds()],
            'models': {},
        })

    graphs = [data['graphs'][i] for i, _, _ in chosen]
    for run in runs:
        model = Megan.load(str(evaluate.run_folder(run) / 'model.ckpt'))
        model.eval()
        for record, info in zip(records, model.forward_graphs(graphs)):
            record['models'][run] = {'pred': round(float(np.asarray(info['graph_output']).reshape(-1)[0]), 4),
                                     'importance': np.round(np.asarray(info['node_importance']), 3).tolist()}
        print(f'collected {run}')

    with open(PATH / 'showcase.json', 'w') as file:
        file.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in records) + '\n]\n')
    print(f'wrote {len(records)} molecules with {len(runs)} runs')
    print({key: sum(r['group'] == key for r in records) for key, *_ in STRATA})


if __name__ == '__main__':
    main()
