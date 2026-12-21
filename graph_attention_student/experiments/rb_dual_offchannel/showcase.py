"""
rb_dual_motifs_v2: data for the page that shows the explanations of several runs next to the true motifs.

    PYTHONPATH=<worktree> python showcase.py [run ...]

Selects SHOWCASE test graphs by their motif composition only (fixed seed, no model output involved) and
writes showcase.json: per graph the nodes (position, colour, true sign), the edges, the value, the motif
counts and, per run, the prediction and the node importances of both channels. Runs are named as in
evaluate.py; without arguments every run of evaluate.DEFAULT_RUNS that has a checkpoint is included, plus
any repeat that exists.
"""
import json
import pathlib
import random
import sys

import numpy as np

from graph_attention_student.torch.megan import Megan

import evaluate

PATH = pathlib.Path(__file__).parent.absolute()
SEED = 7
# (key, label, how many, test on the motif counts)
STRATA = [
    ('none', 'No motif', 3, lambda neg, pos, raw: neg + pos == 0),
    ('one', 'One motif', 8, lambda neg, pos, raw: neg + pos == 1),
    ('same', 'Several motifs, one sign', 6, lambda neg, pos, raw: neg + pos > 1 and (neg == 0 or pos == 0)),
    ('mixed_neg', 'Both signs, net negative', 8, lambda neg, pos, raw: neg > 0 and pos > 0 and raw < 0),
    ('mixed_pos', 'Both signs, net positive', 8, lambda neg, pos, raw: neg > 0 and pos > 0 and raw > 0),
    ('mixed_zero', 'Both signs, cancelling', 7, lambda neg, pos, raw: neg > 0 and pos > 0 and raw == 0),
]
EXTRA_RUNS = ['rep3', 'fs5__off05__rep2', 'fs5__off05__rep3', 'off05__rep2']
COLOURS = {(1.0, 0.0, 0.0): 'red', (0.0, 1.0, 0.0): 'green', (0.0, 0.0, 1.0): 'blue', (0.8, 0.8, 0.8): 'grey',
           (1.0, 0.0, 1.0): 'magenta', (1.0, 1.0, 0.0): 'yellow', (0.0, 1.0, 1.0): 'cyan'}


def main() -> None:
    runs = sys.argv[1:] or [r for r in evaluate.DEFAULT_RUNS + EXTRA_RUNS if (evaluate.run_folder(r) / 'model.ckpt').exists()]
    indices = json.load(open(evaluate.BASELINE / 'test_indices.json'))

    # ~ selection by motif composition
    meta = {}
    for index in indices:
        data = json.load(open(evaluate.DATASET / f'{index:07d}.json'))
        m = data['motifs']
        meta[index] = (m['blue_star'] + m['blue_ring'], m['red_star'] + m['red_ring'], float(data['graph']['graph_labels_raw'][0]), m)
    rng = random.Random(SEED)
    chosen = []
    for key, label, count, test in STRATA:
        pool = sorted(i for i, (neg, pos, raw, _) in meta.items() if test(neg, pos, raw))
        if key == 'one':     # two of each motif type
            picks = []
            for motif in ('blue_star', 'blue_ring', 'red_ring', 'red_star'):
                picks += rng.sample([i for i in pool if meta[i][3][motif] == 1], 2)
        else:
            picks = rng.sample(pool, count)
        chosen += [(i, key, label) for i in picks]

    graphs, records = [], []
    for index, key, label in chosen:
        data = json.load(open(evaluate.DATASET / f'{index:07d}.json'))
        g = data['graph']
        graphs.append({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')})
        truth = np.asarray(g['node_importances_2'])
        positions = np.asarray(g['node_positions'], dtype=float)
        records.append({
            'index': index, 'group': key, 'group_label': label,
            'value': float(data['target'][0]), 'raw': float(g['graph_labels_raw'][0]), 'motifs': data['motifs'],
            'nodes': [{'x': round(float(p[0]), 1), 'y': round(float(p[1]), 1),
                       'c': COLOURS[tuple(round(float(v), 1) for v in a)],
                       't': -1 if t[0] > 0.5 else (1 if t[1] > 0.5 else 0)}
                      for p, a, t in zip(positions, g['node_attributes'], truth)],
            'edges': sorted({tuple(sorted(e)) for e in g['edge_indices']}),
            'models': {},
        })

    for run in runs:
        model = Megan.load(str(evaluate.run_folder(run) / 'model.ckpt'))
        model.eval()
        for record, info in zip(records, model.forward_graphs(graphs)):
            record['models'][run] = {
                'pred': round(float(np.asarray(info['graph_output']).reshape(-1)[0]), 3),
                'importance': np.round(np.asarray(info['node_importance']), 3).tolist(),
            }
        print(f'collected {run}')

    with open(PATH / 'showcase.json', 'w') as file:
        file.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in records) + '\n]\n')
    print(f'wrote {len(records)} graphs with {len(runs)} runs:', ', '.join(runs))
    print({key: sum(r['group'] == key for r in records) for key, *_ in STRATA})


if __name__ == '__main__':
    main()
