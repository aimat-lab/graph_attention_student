"""
rb_dual_motifs_v2: MEGAN explanations against the signed ground truth (node_importances_2: column 0 = node of
a negative motif, column 1 = node of a positive motif).

    PYTHONPATH=<worktree> python signed_truth_baseline.py [results folder of a run] [number of test graphs]

Written for the question whether the off-channel problem found on AqSolDB (the colour of a node follows the
side of the mean its graph is on rather than what the node does) also shows on this benchmark, where the true
sign of every motif node is known. Reports dataset statistics, whether the TRUE motif nodes satisfy the
difference-margin demand, and for the trained model the share of motif nodes shown in their own colour, in
the other colour, or not at all - for all graphs, for graphs with motifs of both signs, and there separately
for motifs on the side of their graph and against it - plus the share of marked background nodes.
signed_truth_details.py adds the recall per motif type and the fidelity test for single nodes.
"""
import json, sys
import numpy as np, torch
from graph_attention_student.torch.megan import Megan

D = '/media/ssd/.visual_graph_datasets/datasets/rb_dual_motifs_v2'
R = sys.argv[1] if len(sys.argv) > 1 else '/media/ssd2/Programming/graph_attention_student/graph_attention_student/experiments/results/vgd_torch__megan__rb_dual_motifs_v2__redesign/debug'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
test = json.load(open(R + '/test_indices.json'))[:N]
def load(i):
    d = json.load(open(f'{D}/{i:07d}.json')); g = d['graph']
    out = {k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')}
    return out, np.asarray(g['node_importances_2']), float(d['target'][0]), float(g['graph_labels_raw'][0]), d['motifs']
items = [load(i) for i in test]
graphs = [x[0] for x in items]; truth = [x[1] for x in items]; y = np.array([x[2] for x in items]); raw = np.array([x[3] for x in items]); motifs = [x[4] for x in items]
# training target statistics from elements outside test / validation
rng = np.random.default_rng(0); val = set(json.load(open(R + '/validation_indices.json'))); tset = set(json.load(open(R + '/test_indices.json')))
sample = [i for i in rng.choice(100002, size=6000, replace=False) if i not in val and i not in tset][:4000]
ys = np.array([json.load(open(f'{D}/{i:07d}.json'))['target'][0] for i in sample]); mean, std = ys.mean(), ys.std()

n_neg = np.array([int(t[:, 0].sum()) for t in truth]); n_pos = np.array([int(t[:, 1].sum()) for t in truth]); n_nodes = np.array([len(t) for t in truth])
has_neg = np.array([m['blue_star'] + m['blue_ring'] > 0 for m in motifs]); has_pos = np.array([m['red_star'] + m['red_ring'] > 0 for m in motifs])
assert ((n_neg > 0) == has_neg).all() and ((n_pos > 0) == has_pos).all(), 'two-channel ground truth disagrees with the motif counts'
kind = np.where(has_neg & has_pos, 'mixed', np.where(has_neg | has_pos, 'single', 'none'))
z = (y - mean) / std
print(f'{len(test)} test graphs | target mean {mean:+.2f} std {std:.2f} | nodes per graph {n_nodes.mean():.1f} | motif nodes per graph {np.mean(n_neg + n_pos):.1f} '
      f'({np.mean((n_neg + n_pos) / n_nodes):.2f} of the nodes)')
print('graphs: ' + ', '.join(f'{k} {np.mean(kind == k):.2f}' for k in ('none', 'single', 'mixed'))
      + f' | mixed graphs whose raw value is 0: {np.mean((kind == "mixed") & (raw == 0)):.3f} | within 0.1 sd of the mean (dead band): {np.mean(np.abs(z) < 0.1):.3f}')
sizes = {}
for m, a, b in zip(motifs, n_neg, n_pos):
    if sum(m.values()) == 1:
        k = [k for k, v in m.items() if v][0]; sizes.setdefault(k, []).append(a + b)
print('nodes per motif (graphs with exactly one motif): ' + ', '.join(f'{k} {np.mean(v):.1f}' for k, v in sizes.items()))

# margin: does the TRUE explanation satisfy on - off >= scale * |z| ?
side = np.where(z > 0, 1, -1)
true_delta = np.where(side > 0, n_pos - n_neg, n_neg - n_pos)
for scale in (4.0, 2.0, 1.0):
    need = scale * np.abs(z); out = np.abs(z) >= 0.1
    print(f'margin scale {scale:g}: the true motif nodes miss the demand in {np.mean((true_delta < need)[out & (kind == "single")]):.2f} of the single-sign graphs '
          f'and {np.mean((true_delta < need)[out & (kind == "mixed")]):.2f} of the mixed graphs; the true explanation of a mixed graph has the WRONG net sign in '
          f'{np.mean((true_delta < 0)[out & (kind == "mixed")]):.2f}')

model = Megan.load(R + '/model.ckpt').eval()
print('model: margin', model.difference_margin_scale, '| rdt', model.rdt_factor, '| off_channel_factor', model.off_channel_factor, '| fidelity_subset_factor', model.fidelity_subset_factor)
infos = model.forward_graphs(graphs)
pred = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos]); imp = [np.asarray(i['node_importance']) for i in infos]
print(f'prediction R2 on these graphs: {1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}')
zp = (pred - mean) / std; pside = np.where(zp > 0, 1, -1)

def shares(sel_nodes_true, colour_true):
    """for ground-truth nodes of one sign: share shown in the right colour / the wrong colour / not shown"""
    r = w = n = t = 0
    for g, (x, tr) in enumerate(zip(imp, truth)):
        s = sel_nodes_true[g]
        if not s.any(): continue
        red = (x[:, 1] >= 0.5) & (x[:, 1] >= x[:, 0]); blue = (x[:, 0] >= 0.5) & (x[:, 0] > x[:, 1])
        right, wrong = (red, blue) if colour_true == 1 else (blue, red)
        r += right[s].sum(); w += wrong[s].sum(); n += (~right & ~wrong)[s].sum(); t += s.sum()
    return r / max(t, 1), w / max(t, 1), n / max(t, 1), t
def line(name, graph_sel, role):
    out = []
    for colour, ch in ((-1, 0), (1, 1)):
        sel = []
        for g, tr in enumerate(truth):
            s = tr[:, ch] > 0.5
            if not graph_sel[g]: s = np.zeros_like(s)
            elif role == 'along': s = s & (pside[g] == colour)
            elif role == 'against': s = s & (pside[g] != colour)
            sel.append(s)
        r, w, n, t = shares(sel, colour); out.append(f'{"negative" if colour < 0 else "positive"} motif nodes (n {t}): own colour {r:.2f}, other colour {w:.2f}, not shown {n:.2f}')
    print(f'{name:58s} ' + ' | '.join(out))
allg = np.ones(len(test), bool)
print('\nmotif nodes against the signed ground truth (marked = importance >= 0.5):')
line('all graphs', allg, 'all'); line('single-sign graphs', kind == 'single', 'all'); line('mixed graphs', kind == 'mixed', 'all')
line('mixed graphs, motif on the side of the graph', kind == 'mixed', 'along'); line('mixed graphs, motif AGAINST the side of the graph', kind == 'mixed', 'against')
line('single-sign graphs, motif against the predicted side', kind == 'single', 'against')
# background: nodes outside every motif
fp_r = fp_b = tot = 0
for x, tr in zip(imp, truth):
    bg = tr.sum(1) < 0.5; fp_r += ((x[:, 1] >= 0.5) & bg).sum(); fp_b += ((x[:, 0] >= 0.5) & bg).sum(); tot += bg.sum()
print(f'background nodes (n {tot}): marked red {fp_r / tot:.3f}, marked blue {fp_b / tot:.3f} | marked nodes per graph {np.mean([(x.max(1) >= 0.5).sum() for x in imp]):.1f} against {np.mean(n_neg + n_pos):.1f} true motif nodes')
both = np.array([(x[:, 0] >= 0.5).any() and (x[:, 1] >= 0.5).any() for x in imp])
print(f'graphs showing both colours: mixed {both[kind == "mixed"].mean():.2f}, single-sign {both[kind == "single"].mean():.2f}, no motif {both[kind == "none"].mean():.2f}')
# prediction error by graph kind
for k in ('none', 'single', 'mixed'):
    s = kind == k; print(f'mean absolute error, {k} graphs: {np.abs(pred - y)[s].mean():.3f}', end='  ')
print()
