"""
Pilot for design B of the "MEGAN on Graph Transformers" study: a MEGAN selector whose masks gate
one small softmax transformer per channel (``MeganSelectPredict`` in ``torch/megan_sp.py``).

Trains one model on a random subsample of rb_dual_motifs_v2 and evaluates it on held-out graphs.
The selector uses the validated redesign recipe (vgd_torch__megan__rb_dual_motifs_v2__redesign.py);
only the schedule is shortened. One arm per invocation:

    python pilot_megan_select_predict.py --__DEBUG__=False --__PREFIX__='"megan"' --MODEL_TYPE='"megan"'
    python pilot_megan_select_predict.py --__DEBUG__=False --__PREFIX__='"sp_gated"' --MODEL_TYPE='"select_predict"'
    python pilot_megan_select_predict.py --__DEBUG__=False --__PREFIX__='"sp_ungated"' --MODEL_TYPE='"select_predict"' --PREDICTOR_GATING=False

The questions, each answered by one block of metrics.json:

- 'prediction': does the select-then-predict model train end to end at all?
- 'explanation': do the masks still mark the motifs (node AUROC against node_importances_2,
  channel 0 = negative motifs, channel 1 = positive motifs)?
- 'mixed': in graphs that contain a negative AND a positive motif, is a motif marked equally
  whether the graph ends up above or below the mean? A channel that can see the graph's label is
  tempted to switch itself off on the wrong side of the mean, because the co-training target asks
  for exactly that.
- 'input_fidelity': randomize the atoms outside (inside) the mask and measure how far the
  prediction moves. With closure intact, randomizing outside the mask should matter little.
- 'readout_fidelity': the existing leave-one-channel-out check, for comparison.
"""
import os
import json
import time
import pathlib
import typing as t

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from sklearn.metrics import r2_score, roc_auc_score
from torch_geometric.loader import DataLoader
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

from graph_attention_student.torch.data import data_list_from_graphs
from graph_attention_student.torch.megan import Megan
from graph_attention_student.torch.megan_sp import MeganSelectPredict

# == DATA ==

# :param VISUAL_GRAPH_DATASET:
#       Folder of the visual graph dataset. Only the json files are read.
VISUAL_GRAPH_DATASET: str = '/media/ssd/.visual_graph_datasets/datasets/rb_dual_motifs_v2'
# :param NUM_TRAIN:
#       Number of randomly drawn training graphs.
NUM_TRAIN: int = 20000
# :param NUM_TEST:
#       Number of randomly drawn test graphs, disjoint from the training graphs.
NUM_TEST: int = 2000
# :param SEED:
#       Seed for the subsample, the initialization and the perturbations.
SEED: int = 42
# :param EXTRA_SIGNAL:
#       'none' keeps the dataset's target. 'green_leaves' adds EXTRA_WEIGHT to the target for every
#       leaf atom (degree 1) of colour index EXTRA_COLOR, which puts predictive information outside
#       the motifs: a model can only show that information in its explanation by marking those
#       atoms. This is the stress test for closure. The ground truth used by the explanation and
#       fidelity metrics then includes those atoms in the channel matching the sign of EXTRA_WEIGHT.
EXTRA_SIGNAL: str = 'none'
# :param EXTRA_WEIGHT:
EXTRA_WEIGHT: float = 1.0
# :param EXTRA_COLOR:
#       One-hot index of the colour that marks the extra atoms. Index 1 is green.
EXTRA_COLOR: int = 1

# == MODEL ==

# :param MODEL_TYPE:
#       'megan' for the unchanged model, 'select_predict' for design B.
MODEL_TYPE: str = 'select_predict'
# :param PREDICTOR_GATING:
#       Gate the predictor's keys and values by the mask and add the null token. False gives a
#       plain transformer that reads every atom, with only the readout still mask-weighted.
PREDICTOR_GATING: bool = True
# :param PREDICTOR_DIM:
PREDICTOR_DIM: int = 64
# :param PREDICTOR_LAYERS:
PREDICTOR_LAYERS: int = 2
# :param PREDICTOR_HEADS:
PREDICTOR_HEADS: int = 4
# :param RWSE_STEPS:
#       Random-walk steps of the structural encoding appended to every predictor token.
RWSE_STEPS: int = 8
# :param AUX_FACTOR:
#       Weight of an auxiliary loss on the selector's own MEGAN head. 0 = pure end to end.
AUX_FACTOR: float = 0.0

# Selector: the validated rb_dual_motifs_v2 redesign configuration.
UNITS: t.List[int] = [64, 64, 64]
HIDDEN_UNITS: int = 128
PROJECTION_UNITS: t.List[int] = [64, 128]
FINAL_UNITS: t.List[int] = [64, 1]
IMPORTANCE_FACTOR: float = 1.0
IMPORTANCE_OFFSET: float = 1.9
SPARSITY_FACTOR: float = 1.0
EXPLANATION_OBJECTIVE: str = 'difference_margin'
DIFFERENCE_MARGIN_SCALE: float = 4.0
REGRESSION_MARGIN: float = 0.1
RDT_FACTOR: float = 1.0
RDT_MASK_ONLY: bool = True
RDT_USE_RAW: bool = True
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
POLAR_FACTOR: float = 0.3
SPREAD_FACTOR: float = 0.5
NORMALIZE_EMBEDDING: bool = True
ATTENTION_AGGREGATION: str = 'max'

# == TRAINING ==

# :param EPOCHS:
EPOCHS: int = 15
# :param BATCH_SIZE:
BATCH_SIZE: int = 64
# :param LEARNING_RATE:
#       Higher than the 2e-5 of the full-scale recipe, which relies on 60k steps on 100k graphs.
LEARNING_RATE: float = 3e-4
# :param NUM_THREADS:
#       CPU threads for torch. The pilot runs on CPU.
NUM_THREADS: int = 6
# :param INIT_REFERENCE:
#       Set the regression reference to the training mean before training. Works around the
#       running-mean update in Megan.training_step, which divides by the sample count before
#       incrementing it, so the first batch sets the reference to batch_size times the batch mean.
#       On a target whose mean is far from zero the resulting first-step error is large enough to
#       inflate Adam's second-moment estimate for the next thousand or so steps. False reproduces
#       the first pilot exactly.
INIT_REFERENCE: bool = False

# == EVALUATION ==

# :param NUM_FIDELITY:
#       Number of test graphs used for the perturbation-based fidelity measures.
NUM_FIDELITY: int = 500
# :param FIDELITY_DRAWS:
#       Independent random replacements per graph, averaged.
FIDELITY_DRAWS: int = 3

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment(
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)


def auroc(scores: np.ndarray, labels: np.ndarray) -> t.Optional[float]:
    if labels.all() or (~labels).all():
        return None
    return float(roc_auc_score(labels, scores))


def node_stats(importances: t.List[np.ndarray],
               truths: t.List[np.ndarray],
               channel: int,
               column: int,
               ) -> dict:
    """
    Compares one mask channel with one ground-truth column, pooled over the nodes of all given
    graphs: AUROC, mean raw importance on and off the motif nodes, and recall / precision at 0.5.
    """
    if len(importances) == 0:
        return {'num_graphs': 0}
    scores = np.concatenate([imp[:, channel] for imp in importances])
    labels = np.concatenate([gt[:, column] for gt in truths]) > 0.5
    selected = scores >= 0.5
    return {
        'num_graphs': len(importances),
        'auroc': auroc(scores, labels),
        'mean_on_motif': float(scores[labels].mean()) if labels.any() else None,
        'mean_off_motif': float(scores[~labels].mean()) if (~labels).any() else None,
        'recall_at_0.5': float(selected[labels].mean()) if labels.any() else None,
        'precision_at_0.5': float(labels[selected].mean()) if selected.any() else None,
    }


def perturbed(graph: dict, nodes: np.ndarray, pool: np.ndarray, rng: np.random.Generator) -> dict:
    """A shallow copy of ``graph`` whose ``nodes`` get feature rows drawn from ``pool``."""
    result = dict(graph)
    features = np.array(graph['node_attributes'], dtype=float)
    indices = np.where(nodes)[0]
    if len(indices):
        features[indices] = pool[rng.integers(0, len(pool), size=len(indices))]
    result['node_attributes'] = features
    return result


def predict(model: Megan, graphs: t.List[dict]) -> np.ndarray:
    return np.array([float(r['graph_output'][0]) for r in model.forward_graphs(graphs, batch_size=256)])


@experiment
def experiment(e: Experiment):
    torch.set_num_threads(e.NUM_THREADS)
    pl.seed_everything(e.SEED, workers=True)
    rng = np.random.default_rng(e.SEED)

    # ~ data
    e.log('loading the dataset subsample...')
    paths = sorted(pathlib.Path(e.VISUAL_GRAPH_DATASET).glob('*.json'))
    chosen = rng.choice(len(paths), size=e.NUM_TRAIN + e.NUM_TEST, replace=False)
    graphs, motifs = [], []
    for index in chosen:
        with open(paths[index]) as file:
            meta = json.load(file)
        graphs.append(meta['graph'])
        motifs.append(meta['motifs'])

    # ~ optional signal outside the motifs
    # truths: ground truth including the extra atoms, used for the explanation and fidelity metrics;
    # truths_motifs: the dataset's motif-only ground truth, used for the label-blindness comparison
    truths_all, truths_motifs, extras = [], [], []
    for graph in graphs:
        truth = np.asarray(graph['node_importances_2'], dtype=float)
        truths_motifs.append(truth.copy())
        extra = np.zeros(len(truth), dtype=bool)
        if e.EXTRA_SIGNAL == 'green_leaves':
            colors = np.asarray(graph['node_attributes']).argmax(axis=1)
            degree = np.bincount(np.asarray(graph['edge_indices'])[:, 0], minlength=len(truth))
            extra = (colors == e.EXTRA_COLOR) & (degree == 1)
            graph['graph_labels'] = [graph['graph_labels'][0] + e.EXTRA_WEIGHT * float(extra.sum())]
            truth[extra, 1 if e.EXTRA_WEIGHT > 0 else 0] = 1.0
        elif e.EXTRA_SIGNAL != 'none':
            raise ValueError(f'unknown EXTRA_SIGNAL {e.EXTRA_SIGNAL}')
        truths_all.append(truth)
        extras.append(extra)
    if e.EXTRA_SIGNAL != 'none':
        e.log(f' * extra signal {e.EXTRA_SIGNAL}: {np.mean([x.sum() for x in extras]):.2f} atoms per graph')

    graphs_train, graphs_test = graphs[:e.NUM_TRAIN], graphs[e.NUM_TRAIN:]
    motifs_test = motifs[e.NUM_TRAIN:]
    extras_test = extras[e.NUM_TRAIN:]
    y_train = np.array([g['graph_labels'][0] for g in graphs_train])
    y_test = np.array([g['graph_labels'][0] for g in graphs_test])
    y_mean = float(y_train.mean())
    e.log(f' * {len(graphs_train)} train / {len(graphs_test)} test graphs, train mean {y_mean:.3f}')

    loader = DataLoader(data_list_from_graphs(graphs_train), batch_size=e.BATCH_SIZE, shuffle=True)

    # ~ model
    common = dict(
        node_dim=len(graphs_train[0]['node_attributes'][0]),
        edge_dim=len(graphs_train[0]['edge_attributes'][0]),
        units=e.UNITS,
        hidden_units=e.HIDDEN_UNITS,
        layer_version='v2',
        projection_units=e.PROJECTION_UNITS,
        final_units=e.FINAL_UNITS,
        num_channels=2,
        importance_mode='regression',
        prediction_mode='regression',
        importance_factor=e.IMPORTANCE_FACTOR,
        importance_offset=e.IMPORTANCE_OFFSET,
        sparsity_factor=e.SPARSITY_FACTOR,
        regression_margin=e.REGRESSION_MARGIN,
        explanation_objective=e.EXPLANATION_OBJECTIVE,
        difference_margin_scale=e.DIFFERENCE_MARGIN_SCALE,
        spread_factor=e.SPREAD_FACTOR,
        polar_factor=e.POLAR_FACTOR,
        rdt_factor=e.RDT_FACTOR,
        rdt_mask_only=e.RDT_MASK_ONLY,
        rdt_use_raw=e.RDT_USE_RAW,
        rdt_warmup=e.RDT_WARMUP,
        rdt_ramp=e.RDT_RAMP,
        normalize_embedding=e.NORMALIZE_EMBEDDING,
        attention_aggregation=e.ATTENTION_AGGREGATION,
        learning_rate=e.LEARNING_RATE,
    )
    if e.MODEL_TYPE == 'megan':
        model = Megan(**common)
    elif e.MODEL_TYPE == 'select_predict':
        model = MeganSelectPredict(
            **common,
            predictor_dim=e.PREDICTOR_DIM,
            predictor_layers=e.PREDICTOR_LAYERS,
            predictor_heads=e.PREDICTOR_HEADS,
            rwse_steps=e.RWSE_STEPS,
            predictor_gating=e.PREDICTOR_GATING,
            aux_factor=e.AUX_FACTOR,
        )
    else:
        raise ValueError(f'unknown MODEL_TYPE {e.MODEL_TYPE}')
    if e.INIT_REFERENCE:
        # with the count set to the training size, the running-mean updates no longer overshoot
        model.running_mean = torch.full_like(model.running_mean, y_mean)
        model.n_samples = torch.full_like(model.n_samples, float(len(y_train)))
        model.regression_reference.data.copy_(model.running_mean)
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    e.log(f' * {type(model).__name__} with {num_parameters} trainable parameters')

    class EpochLog(pl.Callback):

        def on_train_epoch_end(self, trainer, pl_module):
            metrics = trainer.callback_metrics
            keys = ['loss_pred', 'loss_expl', 'loss_spar', 'loss_spread', 'loss_polar', 'loss_rdt', 'margin_met']
            parts = [f'{key}={float(metrics[key]):.3f}' for key in keys if key in metrics]
            e.log(f' epoch {trainer.current_epoch:2d}  ' + '  '.join(parts))

    trainer = pl.Trainer(
        max_epochs=e.EPOCHS,
        accelerator='cpu',
        devices=1,
        logger=CSVLogger(e.path, name='logs'),
        callbacks=[EpochLog()],
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    e.log('training...')
    start = time.time()
    trainer.fit(model, train_dataloaders=loader)
    train_seconds = time.time() - start
    e.log(f' * trained in {train_seconds / 60:.1f} min')
    model.eval()

    # ~ evaluation
    e.log('evaluating...')
    results = model.forward_graphs(graphs_test, batch_size=256)
    y_pred = np.array([float(r['graph_output'][0]) for r in results])
    metrics = {
        'model_type': e.MODEL_TYPE,
        'predictor_gating': bool(e.PREDICTOR_GATING),
        'aux_factor': float(e.AUX_FACTOR),
        'num_parameters': int(num_parameters),
        'train_seconds': float(train_seconds),
        'prediction': {
            'r2': float(r2_score(y_test, y_pred)),
            'mae': float(np.mean(np.abs(y_test - y_pred))),
        },
    }
    if 'graph_output_selector' in results[0]:
        y_selector = np.array([float(r['graph_output_selector'][0]) for r in results])
        metrics['prediction']['r2_selector_head'] = float(r2_score(y_test, y_selector))

    # importances: raw node masks (V, 2); truths: ground truth (V, 2) with column 0 = negative motifs
    importances = [np.asarray(r['node_importance'], dtype=float) for r in results]
    truths = truths_all[e.NUM_TRAIN:]
    truths_motifs_test = truths_motifs[e.NUM_TRAIN:]
    metrics['explanation'] = {
        'channel_0_vs_negative': node_stats(importances, truths, 0, 0),
        'channel_1_vs_positive': node_stats(importances, truths, 1, 1),
        'mask_size': {f'channel_{k}': float(np.mean([(imp[:, k] >= 0.5).sum() for imp in importances]))
                      for k in range(2)},
        'motif_size': {f'column_{k}': float(np.mean([(gt[:, k] > 0.5).sum() for gt in truths]))
                       for k in range(2)},
    }

    num_negative = np.array([m['blue_star'] + m['blue_ring'] for m in motifs_test])
    num_positive = np.array([m['red_ring'] + m['red_star'] for m in motifs_test])
    high = y_test > y_mean
    mixed = (num_negative > 0) & (num_positive > 0)

    def subset(selection):
        indices = np.where(selection)[0]
        return [importances[i] for i in indices], [truths_motifs_test[i] for i in indices]

    metrics['mixed'] = {
        # the same channel and motif type on both sides of the mean; for a label-blind channel the
        # two rows of each pair should look alike
        'channel_0__mixed_low': node_stats(*subset(mixed & ~high), 0, 0),
        'channel_0__mixed_high': node_stats(*subset(mixed & high), 0, 0),
        'channel_1__mixed_high': node_stats(*subset(mixed & high), 1, 1),
        'channel_1__mixed_low': node_stats(*subset(mixed & ~high), 1, 1),
    }
    for k, (on_side, off_side) in enumerate([('mixed_low', 'mixed_high'), ('mixed_high', 'mixed_low')]):
        on = metrics['mixed'][f'channel_{k}__{on_side}'].get('mean_on_motif')
        off = metrics['mixed'][f'channel_{k}__{off_side}'].get('mean_on_motif')
        metrics['mixed'][f'channel_{k}__off_over_on'] = (float(off / on) if (on and off is not None) else None)

    extra_count = np.array([x.sum() for x in extras_test])
    if e.EXTRA_SIGNAL != 'none':
        channel = 1 if e.EXTRA_WEIGHT > 0 else 0
        on_extra = np.concatenate([imp[x, channel] for imp, x in zip(importances, extras_test)])
        on_other = np.concatenate([imp[x, 1 - channel] for imp, x in zip(importances, extras_test)])
        metrics['extra'] = {
            'atoms_per_graph': float(extra_count.mean()),
            'channel': channel,
            'recall_at_0.5': float((on_extra >= 0.5).mean()),
            'mean_importance': float(on_extra.mean()),
            'mean_importance_other_channel': float(on_other.mean()),
        }

    # ~ input-level fidelity
    e.log('perturbation fidelity...')
    fidelity_indices = np.arange(min(e.NUM_FIDELITY, len(graphs_test)))
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=float) for g in graphs_test], axis=0)
    base = y_pred[fidelity_indices]
    deltas = {'outside_mask': [], 'inside_mask': [], 'outside_motifs': [], 'random_same_count': []}
    for _ in range(e.FIDELITY_DRAWS):
        variants = {name: [] for name in deltas}
        for i in fidelity_indices:
            graph = graphs_test[i]
            inside = importances[i].max(axis=1) >= 0.5
            motif = truths[i].max(axis=1) > 0.5
            random = np.zeros(len(inside), dtype=bool)
            random[rng.choice(len(inside), size=int((~inside).sum()), replace=False)] = True
            variants['outside_mask'].append(perturbed(graph, ~inside, pool, rng))
            variants['inside_mask'].append(perturbed(graph, inside, pool, rng))
            variants['outside_motifs'].append(perturbed(graph, ~motif, pool, rng))
            variants['random_same_count'].append(perturbed(graph, random, pool, rng))
        for name, graphs_variant in variants.items():
            deltas[name].append(np.abs(predict(model, graphs_variant) - base))
    std_y = float(y_test.std())
    metrics['input_fidelity'] = {name: float(np.mean(np.concatenate(values)) / std_y)
                                 for name, values in deltas.items()}
    metrics['input_fidelity']['unit'] = 'mean |change of prediction| / std(y_test)'

    # ~ readout-level fidelity (the existing check)
    deviations = model.leave_one_out_deviations([graphs_test[i] for i in fidelity_indices])[:, 0, :]
    metrics['readout_fidelity'] = {
        'channel_0_mean': float(np.mean(-deviations[:, 0])),
        'channel_1_mean': float(np.mean(deviations[:, 1])),
        'channel_0_sign_ok': float(np.mean(-deviations[:, 0] >= 0)),
        'channel_1_sign_ok': float(np.mean(deviations[:, 1] >= 0)),
    }
    # The plain sign rate counts a tiny deviation of the wrong sign as a full failure. Split it by
    # whether the graph contains evidence for the channel at all, and weight it by magnitude.
    has_evidence = [num_negative > 0, num_positive > 0]
    if e.EXTRA_SIGNAL != 'none':
        has_evidence[1 if e.EXTRA_WEIGHT > 0 else 0] = has_evidence[1 if e.EXTRA_WEIGHT > 0 else 0] | (extra_count > 0)
    signed = np.stack([-deviations[:, 0], deviations[:, 1]], axis=1)
    for k in range(2):
        present = has_evidence[k][fidelity_indices]
        values = signed[:, k]
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_present'] = (
            float(np.mean(values[present] >= 0)) if present.any() else None)
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_absent'] = (
            float(np.mean(values[~present] >= 0)) if (~present).any() else None)
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_weighted'] = (
            float(np.abs(values[values >= 0]).sum() / max(np.abs(values).sum(), 1e-12)))

    e['metrics'] = metrics
    with open(os.path.join(e.path, 'metrics.json'), 'w') as file:
        json.dump(metrics, file, indent=2)

    # per-graph values and the weights, so later questions can be answered without retraining
    np.savez_compressed(
        os.path.join(e.path, 'per_graph.npz'),
        y_test=y_test,
        y_pred=y_pred,
        mask_mass=np.array([imp.sum(axis=0) for imp in importances]),
        num_negative=num_negative,
        num_positive=num_positive,
        extra_count=extra_count,
        fidelity_indices=fidelity_indices,
        readout_deviation=deviations,
        delta_outside_mask=np.mean(np.stack(deltas['outside_mask']), axis=0),
        delta_inside_mask=np.mean(np.stack(deltas['inside_mask']), axis=0),
    )
    torch.save(model.state_dict(), os.path.join(e.path, 'model.pt'))

    ex = metrics['explanation']
    fid = metrics['input_fidelity']
    e.log(f"R2 {metrics['prediction']['r2']:.3f} | "
          f"AUROC ch0 {ex['channel_0_vs_negative']['auroc']} ch1 {ex['channel_1_vs_positive']['auroc']} | "
          f"off/on ch0 {metrics['mixed']['channel_0__off_over_on']} ch1 {metrics['mixed']['channel_1__off_over_on']} | "
          f"fidelity out {fid['outside_mask']:.3f} in {fid['inside_mask']:.3f} motifs {fid['outside_motifs']:.3f}"
          + (f" | extra recall {metrics['extra']['recall_at_0.5']:.3f}" if 'extra' in metrics else ''))


experiment.run_if_main()
