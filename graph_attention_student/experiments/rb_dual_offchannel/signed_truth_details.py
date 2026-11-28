"""
rb_dual_motifs_v2: recall per motif type (graphs with exactly one motif), recall in graphs with both signs by
the side of the graph, and the fidelity test for single marked nodes (the node is switched off in its channel's
pooling; its term should act in the channel's direction). See signed_truth_baseline.py.

    PYTHONPATH=<worktree> python signed_truth_details.py
"""
import json, sys
import numpy as np, torch
from graph_attention_student.torch.megan import Megan
D = '/media/ssd/.visual_graph_datasets/datasets/rb_dual_motifs_v2'
R = '/media/ssd2/Programming/graph_attention_student/graph_attention_student/experiments/results/vgd_torch__megan__rb_dual_motifs_v2__redesign/debug'
test = json.load(open(R + '/test_indices.json'))[:3000]
def load(i):
    d = json.load(open(f'{D}/{i:07d}.json')); g = d['graph']
    return ({k: np.asarray(g[k]) for k in ('node_indices', 'node_attributes', 'edge_indices', 'edge_attributes')}, np.asarray(g['node_importances_2']), float(d['target'][0]), d['motifs'])
items = [load(i) for i in test]; graphs = [x[0] for x in items]; truth = [x[1] for x in items]; y = np.array([x[2] for x in items]); motifs = [x[3] for x in items]
model = Megan.load(R + '/model.ckpt').eval()
infos = model.forward_graphs(graphs); imp = [np.asarray(i['node_importance']) for i in infos]
pred = np.array([float(np.asarray(i['graph_output']).reshape(-1)[0]) for i in infos])
# recall by motif type, graphs with exactly one motif
print('graphs with exactly one motif: share of its nodes shown in the right colour / graphs with every node of the motif shown')
for k, ch in (('blue_star', 0), ('blue_ring', 0), ('red_ring', 1), ('red_star', 1)):
    node, full, n = [], [], 0
    for x, t, m in zip(imp, truth, motifs):
        if sum(m.values()) == 1 and m[k] == 1:
            s = t[:, ch] > 0.5; ok = (x[s, ch] >= 0.5) & (x[s, ch] >= x[s, 1 - ch]); node.append(ok.mean()); full.append(ok.all()); n += 1
    print(f'   {k:10s} n {n:4d}: nodes {np.mean(node):.3f}, whole motif {np.mean(full):.3f}')
# same in mixed graphs, by whether the motif type is on the graph's side
print('graphs with both signs: share of nodes shown in the right colour, by sign of the motif and side of the graph (predicted value against 0)')
for ch, name in ((0, 'negative'), (1, 'positive')):
    for side, sname in ((ch == 1, 'graph on the motif\'s side'), (ch != 1, 'graph on the other side')):
        tot = ok = 0
        for x, t, m, p in zip(imp, truth, motifs, pred):
            if (m['blue_star'] + m['blue_ring'] > 0) and (m['red_star'] + m['red_ring'] > 0) and ((p > 0) == side):
                s = t[:, ch] > 0.5; ok += ((x[s, ch] >= 0.5) & (x[s, ch] >= x[s, 1 - ch])).sum(); tot += s.sum()
        print(f'   {name} motif nodes, {sname}: {ok / max(tot, 1):.3f} (n {tot})')
# fidelity of single nodes on 600 graphs: switch one marked node off in its channel
sub = list(range(600)); specs, copies = [], []
for gi in sub:
    x = imp[gi]
    for a in range(len(x)):
        for c in range(2):
            if x[a, c] >= 0.5: specs.append((gi, a, c)); copies.append(graphs[gi])
outs, cursor = [], 0
with torch.no_grad():
    for data in model._loader_from_graphs(copies, batch_size=1024):
        ng = int(data.batch.max()) + 1; mask = torch.ones((data.x.shape[0], 2))
        for j in range(ng):
            gi, a, c = specs[cursor + j]; mask[int(data.ptr[j]) + a, c] = 0.0
        outs.append(model.forward(data, node_mask=mask)['graph_output'].numpy()[:, 0]); cursor += ng
out = np.concatenate(outs); std = y.std()
fid = np.array([(pred[gi] - o) * (1 if c == 1 else -1) for (gi, a, c), o in zip(specs, out)]) / std
is_true = np.array([truth[gi][a, c] > 0.5 for gi, a, c in specs]); ch = np.array([c for _, _, c in specs])
t = 0.02
for c, name in ((1, 'red'), (0, 'blue')):
    s = ch == c
    print(f'{name} marked nodes (n {s.sum()}): term acts with the channel {np.mean(fid[s] > t):.2f}, against it {np.mean(fid[s] < -t):.2f}, no change {np.mean(np.abs(fid[s]) <= t):.2f} '
          f'| true motif nodes only: against {np.mean(fid[s & is_true] < -t):.2f} | marked background nodes (n {(s & ~is_true).sum()}): against {np.mean(fid[s & ~is_true] < -t):.2f}')
