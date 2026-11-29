"""
Mutagenicity: data for the page that shows the explanations of several runs on the same molecules.

    PYTHONPATH=<worktree> python showcase.py run [run ...]

Selects SHOWCASE test molecules by their label and by whether they carry a structural alert (fixed seed, no
model output involved) and writes showcase.json: per molecule the 2D depiction (atoms, bonds), the label,
the alert atoms and, per run, the predicted probability of the mutagenic class and the node importances of
both channels (column 0 = non-mutagenic, column 1 = mutagenic). Runs are named as in evaluate.py.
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
SEED = 11
MIN_ATOMS, MAX_ATOMS = 6, 34
# (key, label, how many, mutagenic?, with alert?)
STRATA = [
    ('mut_alert', 'Mutagenic, with alert', 14, 1, True),
    ('mut_plain', 'Mutagenic, no alert', 8, 1, False),
    ('non_alert', 'Non-mutagenic, with alert', 10, 0, True),
    ('non_plain', 'Non-mutagenic, no alert', 8, 0, False),
]


def alert_names(mol) -> list:
    names = []
    for name, smarts in evaluate.ALERTS.items():
        if name == 'nitro oxygens':
            continue
        if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts)):
            names.append(name)
    return names


def main() -> None:
    runs = sys.argv[1:]
    assert runs, 'name at least one run'
    data = evaluate.load_test()
    rng = random.Random(SEED)

    chosen = []
    for key, label, count, mutagenic, with_alert in STRATA:
        pool = [i for i in range(len(data['indices']))
                if data['labels'][i] == mutagenic and bool(data['alerts'][i].any()) == with_alert
                and MIN_ATOMS <= len(data['alerts'][i]) <= MAX_ATOMS]
        chosen += [(i, key, label) for i in rng.sample(pool, count)]

    records = []
    for i, key, label in chosen:
        mol = Chem.MolFromSmiles(data['smiles'][i])
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol)
        conf = mol.GetConformer()
        polycyclic = bool(data['alerts'][i].any()) and not alert_names(mol)
        records.append({
            'index': int(data['indices'][i]), 'smiles': data['smiles'][i], 'group': key, 'group_label': label,
            'label': int(data['labels'][i]), 'heavy_atoms': mol.GetNumAtoms(),
            'alerts': alert_names(mol) + (['polycyclic aromatic'] if polycyclic or _has_polycyclic(mol) else []),
            'atoms': [{'symbol': a.GetSymbol(), 'charge': a.GetFormalCharge(),
                       'x': round(float(conf.GetAtomPosition(a.GetIdx()).x), 3), 'y': round(-float(conf.GetAtomPosition(a.GetIdx()).y), 3),
                       'alert': bool(data['alerts'][i][a.GetIdx()])} for a in mol.GetAtoms()],
            'bonds': [{'a': b.GetBeginAtomIdx(), 'b': b.GetEndAtomIdx(),
                       'order': 1.5 if b.GetIsAromatic() else float(b.GetBondTypeAsDouble())} for b in mol.GetBonds()],
            'models': {},
        })

    graphs = [data['graphs'][i] for i, _, _ in chosen]
    for run in runs:
        model = Megan.load(str(evaluate.run_folder(run) / 'model.ckpt'))
        model.eval()
        infos = model.forward_graphs(graphs)
        out = np.array([np.asarray(info['graph_output']).reshape(-1) for info in infos])
        prob = evaluate.probabilities(model, out)[:, 1]
        for record, info, p, o in zip(records, infos, prob, out):
            record['models'][run] = {'p': round(float(p), 3), 'pred': int(np.argmax(o)),
                                     'importance': np.round(np.asarray(info['node_importance']), 3).tolist()}
        print(f'collected {run}')

    with open(PATH / 'showcase.json', 'w') as file:
        file.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in records) + '\n]\n')
    print(f'wrote {len(records)} molecules with {len(runs)} runs')
    print({key: sum(r['group'] == key for r in records) for key, *_ in STRATA})


def _has_polycyclic(mol) -> bool:
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in r)]
    systems = []
    for ring in rings:
        merged = [s for s in systems if len(s['atoms'] & ring) >= 2]
        for s in merged:
            systems.remove(s)
        systems.append({'atoms': set(ring).union(*[s['atoms'] for s in merged]), 'rings': 1 + sum(s['rings'] for s in merged)})
    return any(s['rings'] >= evaluate.POLYCYCLIC_MIN_RINGS for s in systems)


if __name__ == '__main__':
    main()
