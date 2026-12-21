"""
Are the marked atoms of a MEGAN explanation enough to sustain the prediction? Post-hoc version of what the
RDT term trains for, on the validation split.

    PYTHONPATH=<worktree> python mask_sufficiency.py [run ...]

A run is the part of the results folder name after 'train_model__megan__aqsoldb_size__'. For every molecule
the node features are blended with those of random atoms of the validation split, exactly as in the RDT
loss: x' = m * x + (1 - m) * x_random, with m the larger of the two channels' raw importance of the atom.
The prediction on the blended molecule is compared with the prediction on the intact one. Per run:

- kept: mean of m over all atoms, the share of the molecule the explanation keeps,
- mask: mean |change of the prediction| in standard deviations of the target when the atoms are kept
  according to the explanation,
- shuffled: the same with the explanation's values assigned to random atoms of the molecule, so the same
  amount is kept but in the wrong places. The explanation carries information about where the prediction
  comes from only as far as 'mask' is below 'shuffled',
- nothing kept: every atom replaced, the scale of the change,
- by how marked a molecule is: 'mask' for molecules with no marked atom (no importance >= 0.5) and for
  the others.

Every number is the mean over DRAWS random replacements.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from visual_graph_datasets.util import dynamic_import

from graph_attention_student.torch.megan import Megan

PATH = pathlib.Path(__file__).parent.absolute()
DATA_PATH = PATH / 'data'
RESULTS = PATH.parent / 'results'
PROCESSING_PATH = PATH.parent.parent / 'assets' / 'molecule_processing.py'

DEFAULT_RUNS = ['residual', 'residual__m2', 'residual__m2__rdt03', 'residual__m2__rdt0']
DRAWS = 5
SEED = 0


def predict(model, graphs: list) -> np.ndarray:
    return np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in model.forward_graphs(graphs)])


def blended(graphs: list, masks: list, pool: np.ndarray, rng: np.random.Generator) -> list:
    out = []
    for g, m in zip(graphs, masks):
        x = np.asarray(g['node_attributes'], dtype=np.float32)
        noise = pool[rng.integers(0, len(pool), size=len(x))]
        out.append({**g, 'node_attributes': m[:, None] * x + (1.0 - m[:, None]) * noise})
    return out


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    df = pd.read_csv(DATA_PATH / 'aqsoldb_size.csv').set_index('index')
    split = json.load(open(DATA_PATH / 'split.json'))
    processing = dynamic_import(str(PROCESSING_PATH), 'process').processing
    ids = split['val']
    graphs = [processing.process(df.smiles[i]) for i in ids]
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=np.float32) for g in graphs])
    std = df.loc[split['train'], 'residual'].std()

    rows = []
    for run in runs:
        folder = RESULTS / f'train_model__megan__aqsoldb_size__{run}' / 'debug'
        if not (folder / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        assert not (folder / 'graph_attr_stats.json').exists(), 'runs with graph-level inputs are not handled here'
        model = Megan.load(str(folder / 'model.ckpt'))
        model.eval()
        infos = model.forward_graphs(graphs)
        base = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])
        masks = [np.asarray(i['node_importance']).max(axis=1).astype(np.float32) for i in infos]
        marked = np.array([(m >= 0.5).any() for m in masks])

        rng = np.random.default_rng(SEED)
        d_mask, d_shuffled, d_none = [], [], []
        for _ in range(DRAWS):
            d_mask.append(np.abs(predict(model, blended(graphs, masks, pool, rng)) - base))
            shuffled = [rng.permutation(m) for m in masks]
            d_shuffled.append(np.abs(predict(model, blended(graphs, shuffled, pool, rng)) - base))
            zeros = [np.zeros_like(m) for m in masks]
            d_none.append(np.abs(predict(model, blended(graphs, zeros, pool, rng)) - base))
        d_mask, d_shuffled, d_none = (np.mean(d, axis=0) / std for d in (d_mask, d_shuffled, d_none))

        rows.append({
            'run': run,
            'kept': float(np.mean(np.concatenate(masks))),
            'mask': float(d_mask.mean()), 'shuffled': float(d_shuffled.mean()), 'nothing_kept': float(d_none.mean()),
            'unmarked_molecules': float(1 - marked.mean()),
            'mask_unmarked': float(d_mask[~marked].mean()) if (~marked).any() else float('nan'),
            'mask_marked': float(d_mask[marked].mean()),
        })
        print(f'collected {run}')

    pd.set_option('display.width', 250)
    print('\n== change of the prediction (in standard deviations of the target) when atoms are replaced at random')
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    with open(DATA_PATH / 'mask_sufficiency.json', 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
