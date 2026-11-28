"""
Extract predictions and node explanations of the trained AqSolDB size models (ARMS) for the showcase
molecules (select_molecules.py) into data/showcase_explanations.json, the input of the comparison page.

    PYTHONPATH=<worktree> python extract_explanations.py

Per molecule: the shared 2D depiction (atom positions, bonds), the measured logS, V, the size-only
MLP's prediction, and per model the prediction on its own target, the prediction mapped back to logS
and the raw node importance of both channels (channel 0 = negative, 1 = positive, in the sense of the
model's own target - see the arms' CHANNEL_INFOS).
"""
import json
import pathlib

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor

from graph_attention_student.torch.megan import Megan
from visual_graph_datasets.util import dynamic_import

RDLogger.DisableLog('rdApp.*')

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

ARMS = {
    'normal': {'target_mode': 'logs', 'column': 'logs'},
    # the normal model with DIFFERENCE_MARGIN_SCALE 2 instead of 8
    'normal__m2': {'target_mode': 'logs', 'column': 'logs'},
    'per_volume': {'target_mode': 'per_volume', 'column': 'logs_per_vx'},
    'residual': {'target_mode': 'residual', 'column': 'residual'},
    # the residual model that also gets the standardised volume and size-MLP prediction as graph-level inputs
    'residual_in_concat': {'target_mode': 'residual', 'column': 'residual'},
    # the residual model with DIFFERENCE_MARGIN_SCALE 4 and 2 instead of 8
    'residual__m4': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2': {'target_mode': 'residual', 'column': 'residual'},
    # two more seeds at scale 2, and scale 1 and 0.5
    'residual__m2__s43': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__s44': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m1': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m05': {'target_mode': 'residual', 'column': 'residual'},
    # margin scale 2 with the RDT weight lowered from 1.0 to 0.6, 0.3 and 0
    'residual__m2__rdt06': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__rdt03': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__rdt0': {'target_mode': 'residual', 'column': 'residual'},
    # margin scale 2 with the subset fidelity term (fs = its weight) and / or a lowered off-channel weight
    'residual__m2__fs1': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__off03': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off03': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off0': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off07': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off05': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off03__s43': {'target_mode': 'residual', 'column': 'residual'},
    'residual__m2__fs5__off03__s44': {'target_mode': 'residual', 'column': 'residual'},
}


def main() -> None:
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    with open(DATA_PATH / 'showcase_molecules.json') as file:
        showcase = json.load(file)
    with open(DATA_PATH / 'split.json') as file:
        test = set(json.load(file)['test'])
    assert all(r['index'] in test for r in showcase), 'showcase molecules must come from the test split'

    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    graphs = []
    for record in showcase:
        graph = processing.process(record['smiles'])
        mol = Chem.MolFromSmiles(record['smiles'])
        assert len(graph['node_indices']) == mol.GetNumAtoms(), record['smiles']
        graphs.append(graph)

    outputs = {}
    for arm, info in ARMS.items():
        folder = RESULTS / f'train_model__megan__aqsoldb_size__{arm}' / 'debug'
        model = Megan.load(str(folder / 'model.ckpt'))
        model.eval()
        arm_graphs = graphs
        if (folder / 'graph_attr_stats.json').exists():
            stats = json.load(open(folder / 'graph_attr_stats.json'))
            arm_graphs = []
            for g, record in zip(graphs, showcase):
                z = (df.loc[record['index'], stats['columns']].to_numpy(dtype=float) - np.array(stats['mean'])) / np.array(stats['std'])
                arm_graphs.append({**g, 'graph_attributes': z.astype(np.float32)})
        infos = model.forward_graphs(arm_graphs)
        outputs[arm] = infos
        print(arm, 'node_importance shape of first graph:', np.asarray(infos[0]['node_importance']).shape)

    molecules = []
    for n, record in enumerate(showcase):
        row = df.loc[record['index']]
        mol = Chem.MolFromSmiles(record['smiles'])
        rdDepictor.SetPreferCoordGen(True)
        rdDepictor.Compute2DCoords(mol)
        conf = mol.GetConformer()
        xy = np.array([[conf.GetAtomPosition(i).x, -conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
        entry = {
            **record,
            'name': f'#{record["index"]}',
            'vx': float(row.vx),
            'size_mlp': float(row.size_mlp),
            'atoms': [{'symbol': a.GetSymbol(), 'charge': a.GetFormalCharge(),
                       'x': round(float(xy[a.GetIdx(), 0]), 3), 'y': round(float(xy[a.GetIdx(), 1]), 3)}
                      for a in mol.GetAtoms()],
            'bonds': [{'a': b.GetBeginAtomIdx(), 'b': b.GetEndAtomIdx(),
                       'order': 1.5 if b.GetIsAromatic() else float(b.GetBondTypeAsDouble())}
                      for b in mol.GetBonds()],
            'models': {},
        }
        for arm, info in ARMS.items():
            out = outputs[arm][n]
            pred = float(np.asarray(out['graph_output']).reshape(-1)[0])
            if info['target_mode'] == 'logs':
                logs_pred = pred
            elif info['target_mode'] == 'per_volume':
                logs_pred = pred * float(row.vx)
            else:
                logs_pred = pred + float(row.size_mlp)
            importance = np.asarray(out['node_importance'])
            entry['models'][arm] = {
                'target_value': float(row[info['column']]),
                'target_pred': pred,
                'logs_pred': logs_pred,
                'importance': np.round(importance, 4).tolist(),
            }
        molecules.append(entry)

    with open(DATA_PATH / 'showcase_explanations.json', 'w') as file:
        json.dump(molecules, file)
    print(f'wrote {len(molecules)} molecules')
    for arm in ARMS:
        err = [abs(m['models'][arm]['logs_pred'] - m['logs']) for m in molecules]
        print(f'{arm:20s} showcase MAE on logS: {np.mean(err):.3f}')


if __name__ == '__main__':
    main()
