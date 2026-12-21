"""
rb_dual_motifs_v2: one table of explanation measures against the signed ground truth for several runs.

    PYTHONPATH=<worktree> python evaluate.py [run ...]

A run is either a path to a results folder (containing model.ckpt) or the part of an experiment name after
'vgd_torch__megan__rb_dual_motifs_v2__redesign__' in this worktree's results. 'baseline' is the redesign
model that existed before this test (main checkout). Without arguments: the baseline, its repeat and the
four arms of wave 1. All runs are scored on the same test graphs (the baseline's test_indices.json).

Ground truth: node_importances_2, column 0 = node of a negative motif (blue star -2, blue ring -1), column 1
= node of a positive motif (red ring +1, red star +2). A node counts as shown in a colour when its
importance in that channel is at least 0.5 and not below the other channel's.

Measures per run
- r2: prediction on the test graphs.
- negative / positive motif nodes shown in their own colour, in the other colour, not shown.
- the same in graphs with motifs of both signs, separately for motifs on the side of their graph (sign of
  the prediction) and against it - the off-channel question.
- per motif type, in graphs with exactly one motif: share of its nodes shown, and share of graphs in which
  the whole motif is shown; for the rings also the mean importance of their weakest node.
- background: share of the nodes outside every motif that is marked; marked nodes per graph.
- nodes marked in both channels.
- fidelity of single nodes (FIDELITY_GRAPHS graphs): a marked node is switched off in its channel's pooling
  and its term should act in the channel's direction; reported is the share acting against it.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

from graph_attention_student.torch.megan import Megan

PATH = pathlib.Path(__file__).parent.absolute()
RESULTS = PATH.parent / 'results'
DATASET = pathlib.Path('/media/ssd2/.visual_graph_datasets/datasets/rb_dual_motifs_v2')
BASELINE = pathlib.Path('/media/ssd2/Programming/graph_attention_student/graph_attention_student/experiments/results/'
                        'vgd_torch__megan__rb_dual_motifs_v2__redesign/debug')
DEFAULT_RUNS = ['baseline', 'rep2', 'fs5', 'fs5__off07', 'fs5__off05', 'off05']
FIDELITY_GRAPHS = 600
TERM_TAU = 0.02
MOTIFS = [('blue_star', 0), ('blue_ring', 0), ('red_ring', 1), ('red_star', 1)]


def run_folder(run: str) -> pathlib.Path:
    if run == 'baseline':
        return BASELINE
    if pathlib.Path(run).exists():
        return pathlib.Path(run)
    return RESULTS / f'vgd_torch__megan__rb_dual_motifs_v2__redesign__{run}' / 'debug'


def load_test_graphs() -> dict:
    indices = json.load(open(BASELINE / 'test_indices.json'))
    graphs, truth, target, motifs = [], [], [], []
    for index in indices:
        data = json.load(open(DATASET / f'{index:07d}.json'))
        g = data['graph']
        graphs.append({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')})
        truth.append(np.asarray(g['node_importances_2']) > 0.5)
        target.append(float(data['target'][0]))
        motifs.append(data['motifs'])
    return {'indices': indices, 'graphs': graphs, 'truth': truth, 'target': np.array(target), 'motifs': motifs}


def shown(importance: np.ndarray) -> tuple:
    blue = (importance[:, 0] >= 0.5) & (importance[:, 0] > importance[:, 1])
    red = (importance[:, 1] >= 0.5) & (importance[:, 1] >= importance[:, 0])
    return blue, red


def node_shares(masks: list, truth: list, channel: int, select: list) -> dict:
    """Of the true nodes of one sign (restricted by select): share in the own colour / other colour / not shown."""
    own = other = none = total = 0
    for (blue, red), t, s in zip(masks, truth, select):
        nodes = t[:, channel] & s
        if not nodes.any():
            continue
        right, wrong = (red, blue) if channel == 1 else (blue, red)
        own += right[nodes].sum()
        other += wrong[nodes].sum()
        none += (~right & ~wrong)[nodes].sum()
        total += nodes.sum()
    total = max(int(total), 1)
    return {'own': own / total, 'other': other / total, 'none': none / total, 'n': total}


def single_node_fidelity(model, graphs: list, importance: list, pred: np.ndarray, std: float) -> dict:
    specs, copies = [], []
    for g_index in range(min(FIDELITY_GRAPHS, len(graphs))):
        x = importance[g_index]
        for node in range(len(x)):
            for channel in range(2):
                if x[node, channel] >= 0.5:
                    specs.append((g_index, node, channel))
                    copies.append(graphs[g_index])
    outs, cursor = [], 0
    with torch.no_grad():
        for data in model._loader_from_graphs(copies, batch_size=1024):
            num_graphs = int(data.batch.max()) + 1
            mask = torch.ones((data.x.shape[0], 2))
            for j in range(num_graphs):
                _, node, channel = specs[cursor + j]
                mask[int(data.ptr[j]) + node, channel] = 0.0
            outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy()[:, 0])
            cursor += num_graphs
    out = np.concatenate(outs)
    fidelity = np.array([(pred[g] - o) * (1 if c == 1 else -1) for (g, _, c), o in zip(specs, out)]) / std
    channel = np.array([c for _, _, c in specs])
    return {'red_against': float(np.mean(fidelity[channel == 1] < -TERM_TAU)),
            'blue_against': float(np.mean(fidelity[channel == 0] < -TERM_TAU))}


def evaluate(run: str, data: dict) -> dict:
    folder = run_folder(run)
    model = Megan.load(str(folder / 'model.ckpt'))
    model.eval()
    graphs, truth, y, motifs = data['graphs'], data['truth'], data['target'], data['motifs']
    infos = model.forward_graphs(graphs)
    pred = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])
    importance = [np.asarray(i['node_importance']) for i in infos]
    masks = [shown(x) for x in importance]

    has_neg = np.array([t[:, 0].any() for t in truth])
    has_pos = np.array([t[:, 1].any() for t in truth])
    mixed = has_neg & has_pos
    side = np.where(pred > 0, 1, 0)                     # the channel of the graph's side
    everything = [np.ones(len(t), bool) for t in truth]
    in_mixed = lambda keep: [np.full(len(t), bool(m and k)) for t, m, k in zip(truth, mixed, keep)]

    row = {
        'run': run,
        'settings': f'subset fidelity {model.fidelity_subset_factor:g}, off-channel {model.off_channel_factor:g}, margin {model.difference_margin_scale:g}',
        'r2': float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'mae': float(np.abs(pred - y).mean()),
    }
    for channel, name in ((0, 'neg'), (1, 'pos')):
        s = node_shares(masks, truth, channel, everything)
        row.update({f'{name}_own': s['own'], f'{name}_other': s['other'], f'{name}_none': s['none']})
        along = node_shares(masks, truth, channel, in_mixed(side == channel))
        against = node_shares(masks, truth, channel, in_mixed(side != channel))
        row.update({f'{name}_mixed_along_own': along['own'], f'{name}_mixed_against_own': against['own'],
                    f'{name}_mixed_against_other': against['other'], f'{name}_mixed_against_n': against['n']})

    for motif, channel in MOTIFS:
        nodes, whole, weakest = [], [], []
        for x, (blue, red), t, m in zip(importance, masks, truth, motifs):
            if sum(m.values()) == 1 and m[motif] == 1:
                sel = t[:, channel]
                ok = (red if channel == 1 else blue)[sel]
                nodes.append(ok.mean())
                whole.append(ok.all())
                weakest.append(x[sel, channel].min())
        row.update({f'{motif}_nodes': float(np.mean(nodes)), f'{motif}_whole': float(np.mean(whole)),
                    f'{motif}_weakest_node': float(np.mean(weakest)), f'{motif}_graphs': len(nodes)})

    background = marked_bg = both = nodes_total = 0
    for x, t in zip(importance, truth):
        bg = ~t.any(axis=1)
        background += bg.sum()
        marked_bg += (x[bg].max(axis=1) >= 0.5).sum()
        both += ((x[:, 0] >= 0.5) & (x[:, 1] >= 0.5)).sum()
        nodes_total += len(x)
    row['background_marked'] = float(marked_bg / background)
    row['marked_per_graph'] = float(np.mean([(x.max(axis=1) >= 0.5).sum() for x in importance]))
    row['true_per_graph'] = float(np.mean([t.any(axis=1).sum() for t in truth]))
    row['both_channels'] = float(both / nodes_total)
    two = np.array([b.any() and r.any() for b, r in masks])
    row['mixed_graphs_two_colours'] = float(two[mixed].mean())
    row['single_sign_graphs_two_colours'] = float(two[(has_neg | has_pos) & ~mixed].mean())
    row.update(single_node_fidelity(model, graphs, importance, pred, float(y.std())))

    if (folder / 'report.json').exists():
        report = json.load(open(folder / 'report.json'))
        row['diagnostic'] = report['overall']['verdict']
        row['explanation_auc'] = report['axes']['explanation_accuracy'].get('mean_auc')
    return row


def main() -> None:
    runs = sys.argv[1:] or DEFAULT_RUNS
    data = load_test_graphs()
    print(f'{len(data["graphs"])} test graphs')
    rows = []
    for run in runs:
        if not (run_folder(run) / 'model.ckpt').exists():
            print(f'missing: {run}')
            continue
        rows.append(evaluate(run, data))
        print(f'evaluated {run}')
    pd.set_option('display.width', 260)
    pd.set_option('display.max_rows', 200)
    table = pd.DataFrame(rows).set_index('run').T
    print(table.to_string(float_format=lambda v: f'{v:.3f}'))
    with open(PATH / 'evaluation.json', 'w') as file:
        json.dump(rows, file, indent=1)


if __name__ == '__main__':
    main()
