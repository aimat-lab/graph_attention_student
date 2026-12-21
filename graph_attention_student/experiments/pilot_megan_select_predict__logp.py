"""
ClogP variant of the design-B pilot (pilot_megan_select_predict.py): the same three arms on the
``logp`` visual graph dataset, 9,268 AqSolDB molecules labelled with RDKit Crippen logP.

Crippen logP is a sum of per-atom contributions, so every atom has an exact ground-truth
attribution: the RDKit contribution of the heavy atom plus those of its hydrogens. These add up
to the label exactly. Channel 0 is compared with the atoms below -CONTRIB_THRESHOLD, channel 1
with the atoms above it, and the signed explanation (channel 1 minus channel 0) is correlated
with the contributions directly.

The selector recipe is the pilot's, except that polarization is lowered to 0.1 as in the
molecular port of the redesign (vgd_torch__megan__mutagenicity__redesign.py). One arm per
invocation:

    python pilot_megan_select_predict__logp.py --__DEBUG__=False --__PREFIX__='"megan"' --MODEL_TYPE='"megan"'
    python pilot_megan_select_predict__logp.py --__DEBUG__=False --__PREFIX__='"sp_gated"' --MODEL_TYPE='"select_predict"'
    python pilot_megan_select_predict__logp.py --__DEBUG__=False --__PREFIX__='"sp_ungated"' --MODEL_TYPE='"select_predict"' --PREDICTOR_GATING=False

The metrics.json blocks are those of the pilot, plus 'attribution' for the comparison with the
exact contributions and, for the B arms, 'token_swap': the predictor tokens of the atoms outside
the explanation are exchanged with those of other molecules while the selector stays as it is, so
whatever the prediction loses was read from atoms the explanation does not show.

With CONTRIB_SIGN and EXACT_TRUTH the contributions can also serve as a proxy reference for a
related target; pilot_megan_select_predict__aqsoldb.py uses them that way for the solubility.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import pearsonr, spearmanr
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
VISUAL_GRAPH_DATASET: str = '/media/ssd/.visual_graph_datasets/datasets/logp'
# :param NUM_TEST:
#       Number of held-out molecules. All other molecules are used for training.
NUM_TEST: int = 1000
# :param SEED:
#       Seed of the split, the model initialization and the perturbations.
SEED: int = 42
# :param CONTRIB_THRESHOLD:
#       Atoms whose Crippen contribution is below minus this value are the ground truth of
#       channel 0, atoms above it the ground truth of channel 1.
CONTRIB_THRESHOLD: float = 0.3
# :param CONTRIB_SIGN:
#       Factor applied to the Crippen contributions before they serve as the reference. 1.0 for
#       ClogP itself; -1.0 turns them into a proxy for a target that falls as logP rises, such as
#       the solubility of pilot_megan_select_predict__aqsoldb.py.
CONTRIB_SIGN: float = 1.0
# :param EXACT_TRUTH:
#       Whether the contributions of a molecule have to add up to its label. That is the check
#       of the exact ground truth for ClogP; for a proxy it would discard every molecule.
EXACT_TRUTH: bool = True

# == MODEL ==

# :param MODEL_TYPE:
#       'megan' for the plain model, 'select_predict' for design B.
MODEL_TYPE: str = 'select_predict'
# :param PREDICTOR_GATING:
#       Whether the predictor's attention is gated by the selector's mask (design B) or reads
#       every atom (the closure ablation).
PREDICTOR_GATING: bool = True
PREDICTOR_DIM: int = 64
PREDICTOR_LAYERS: int = 2
PREDICTOR_HEADS: int = 4
RWSE_STEPS: int = 8
AUX_FACTOR: float = 0.0

# The selector recipe of the pilot, with the molecular polarization.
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
POLAR_FACTOR: float = 0.1
SPREAD_FACTOR: float = 0.5
NORMALIZE_EMBEDDING: bool = True
ATTENTION_AGGREGATION: str = 'max'

# == TRAINING ==

# :param EPOCHS:
#       The molecules average 16 atoms, so an epoch costs about a fifth of a pilot epoch.
EPOCHS: int = 60
BATCH_SIZE: int = 64
LEARNING_RATE: float = 3e-4
# :param NUM_THREADS:
#       CPU threads for torch.
NUM_THREADS: int = 6

# == EVALUATION ==

# :param NUM_FIDELITY:
#       Number of test molecules used for the perturbation fidelity.
NUM_FIDELITY: int = 500
# :param FIDELITY_DRAWS:
#       Random perturbations per molecule and condition.
FIDELITY_DRAWS: int = 3
# :param TOKEN_SWAPS:
#       The token-swap conditions of the B arms: a name, the mask value below which an atom
#       counts as outside the explanation, and which part of its token is exchanged ('all',
#       'embedding' or 'rwse').
TOKEN_SWAPS: list = [
    ('below_0.1', 0.1, 'all'),
    ('below_0.5', 0.5, 'all'),
    ('below_0.5_embedding', 0.5, 'embedding'),
    ('below_0.5_rwse', 0.5, 'rwse'),
]

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment(
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)


def crippen_contributions(smiles: str) -> np.ndarray:
    """Per-atom Crippen logP contributions, each hydrogen's contribution added to its heavy atom."""
    mol = Chem.MolFromSmiles(smiles)
    mol_h = Chem.AddHs(mol)
    values = np.array([logp for logp, _ in rdMolDescriptors._CalcCrippenContribs(mol_h)])
    # AddHs appends the hydrogens after the heavy atoms
    result = values[:mol.GetNumAtoms()].copy()
    for atom in mol_h.GetAtoms():
        if atom.GetIdx() >= mol.GetNumAtoms():
            result[atom.GetNeighbors()[0].GetIdx()] += values[atom.GetIdx()]
    return result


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
    graphs: AUROC, mean raw importance on and off the truth nodes, and recall / precision at 0.5.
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
    RDLogger.DisableLog('rdApp.*')

    # ~ data
    e.log('loading the molecules and their Crippen contributions...')
    paths = sorted(pathlib.Path(e.VISUAL_GRAPH_DATASET).glob('*.json'))
    graphs, contribs = [], []
    for path in paths:
        with open(path) as file:
            meta = json.load(file)
        graph = meta['graph']
        contrib = e.CONTRIB_SIGN * crippen_contributions(meta['smiles'])
        # the contributions have to line up with the graph's nodes and, as the exact ground
        # truth, add up to its label
        if len(contrib) != len(graph['node_attributes']):
            continue
        if e.EXACT_TRUTH and abs(contrib.sum() - graph['graph_labels'][0]) > 1e-3:
            continue
        graphs.append(graph)
        contribs.append(contrib)
    e.log(f' * {len(graphs)} of {len(paths)} molecules have contributions matching the graph'
          + (' and label' if e.EXACT_TRUTH else ''))

    # truths: (V, 2) ground truth, column 0 = atoms that lower logP, column 1 = atoms that raise it
    truths = [np.stack([c < -e.CONTRIB_THRESHOLD, c > e.CONTRIB_THRESHOLD], axis=1).astype(float)
              for c in contribs]

    order = rng.permutation(len(graphs))
    test_index, train_index = order[:e.NUM_TEST], order[e.NUM_TEST:]
    graphs_train = [graphs[i] for i in train_index]
    graphs_test = [graphs[i] for i in test_index]
    truths_test = [truths[i] for i in test_index]
    contribs_test = [contribs[i] for i in test_index]
    y_train = np.array([g['graph_labels'][0] for g in graphs_train])
    y_test = np.array([g['graph_labels'][0] for g in graphs_test])
    y_mean = float(y_train.mean())
    e.log(f' * {len(graphs_train)} train / {len(graphs_test)} test molecules, train mean {y_mean:.3f}')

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

    # importances: raw node masks (V, 2), in the same column order as the truths
    importances = [np.asarray(r['node_importance'], dtype=float) for r in results]
    metrics['explanation'] = {
        'channel_0_vs_negative': node_stats(importances, truths_test, 0, 0),
        'channel_1_vs_positive': node_stats(importances, truths_test, 1, 1),
        'mask_size': {f'channel_{k}': float(np.mean([(imp[:, k] >= 0.5).sum() for imp in importances]))
                      for k in range(2)},
        'truth_size': {f'column_{k}': float(np.mean([(gt[:, k] > 0.5).sum() for gt in truths_test]))
                       for k in range(2)},
    }

    # The signed explanation against the exact contributions. An atom that is in neither mask
    # has a signed value of zero and so never counts as agreeing in sign.
    signed = np.concatenate([imp[:, 1] - imp[:, 0] for imp in importances])
    values = np.concatenate(contribs_test)
    marked = np.concatenate([imp.max(axis=1) >= 0.5 for imp in importances])
    strong = np.abs(values) > e.CONTRIB_THRESHOLD
    per_molecule = [spearmanr(imp[:, 1] - imp[:, 0], c)[0]
                    for imp, c in zip(importances, contribs_test)
                    if len(c) >= 3 and np.ptp(c) > 0 and np.ptp(imp[:, 1] - imp[:, 0]) > 0]
    metrics['attribution'] = {
        'pearson': float(pearsonr(signed, values)[0]),
        'spearman': float(spearmanr(signed, values)[0]),
        'spearman_per_molecule': float(np.nanmean(per_molecule)),
        'strong_share_marked': float(marked[strong].mean()),
        'strong_sign_agreement': float(np.mean(np.sign(signed[strong]) == np.sign(values[strong]))),
        'strong_marked_sign_agreement': float(np.mean(
            np.sign(signed[strong & marked]) == np.sign(values[strong & marked]))),
    }

    num_negative = np.array([int((c < -e.CONTRIB_THRESHOLD).sum()) for c in contribs_test])
    num_positive = np.array([int((c > e.CONTRIB_THRESHOLD).sum()) for c in contribs_test])
    high = y_test > y_mean
    mixed = (num_negative > 0) & (num_positive > 0)

    def subset(selection):
        indices = np.where(selection)[0]
        return [importances[i] for i in indices], [truths_test[i] for i in indices]

    metrics['mixed'] = {
        # the same channel and truth column on both sides of the mean; for a label-blind channel
        # the two rows of each pair should look alike
        'channel_0__mixed_low': node_stats(*subset(mixed & ~high), 0, 0),
        'channel_0__mixed_high': node_stats(*subset(mixed & high), 0, 0),
        'channel_1__mixed_high': node_stats(*subset(mixed & high), 1, 1),
        'channel_1__mixed_low': node_stats(*subset(mixed & ~high), 1, 1),
    }
    for k, (on_side, off_side) in enumerate([('mixed_low', 'mixed_high'), ('mixed_high', 'mixed_low')]):
        on = metrics['mixed'][f'channel_{k}__{on_side}'].get('mean_on_motif')
        off = metrics['mixed'][f'channel_{k}__{off_side}'].get('mean_on_motif')
        metrics['mixed'][f'channel_{k}__off_over_on'] = (float(off / on) if (on and off is not None) else None)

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
            motif = truths_test[i].max(axis=1) > 0.5
            random = np.zeros(len(inside), dtype=bool)
            random[rng.choice(len(inside), size=int((~inside).sum()), replace=False)] = True
            variants['outside_mask'].append(perturbed(graph, ~inside, pool, rng))
            variants['inside_mask'].append(perturbed(graph, inside, pool, rng))
            variants['outside_motifs'].append(perturbed(graph, ~motif, pool, rng))
            variants['random_same_count'].append(perturbed(graph, random, pool, rng))
        for name, graphs_variant in variants.items():
            deltas[name].append(np.abs(predict(model, graphs_variant) - base))
    std_y = float(y_test.std())
    metrics['input_fidelity'] = {name: float(np.mean(np.concatenate(values_)) / std_y)
                                 for name, values_ in deltas.items()}
    metrics['input_fidelity']['unit'] = 'mean |change of prediction| / std(y_test)'

    # ~ readout-level fidelity (the existing check)
    deviations = model.leave_one_out_deviations([graphs_test[i] for i in fidelity_indices])[:, 0, :]
    metrics['readout_fidelity'] = {
        'channel_0_mean': float(np.mean(-deviations[:, 0])),
        'channel_1_mean': float(np.mean(deviations[:, 1])),
        'channel_0_sign_ok': float(np.mean(-deviations[:, 0] >= 0)),
        'channel_1_sign_ok': float(np.mean(deviations[:, 1] >= 0)),
    }
    has_evidence = [num_negative > 0, num_positive > 0]
    signed_deviation = np.stack([-deviations[:, 0], deviations[:, 1]], axis=1)
    for k in range(2):
        present = has_evidence[k][fidelity_indices]
        values_k = signed_deviation[:, k]
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_present'] = (
            float(np.mean(values_k[present] >= 0)) if present.any() else None)
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_absent'] = (
            float(np.mean(values_k[~present] >= 0)) if (~present).any() else None)
        metrics['readout_fidelity'][f'channel_{k}_sign_ok_weighted'] = (
            float(np.abs(values_k[values_k >= 0]).sum() / max(np.abs(values_k).sum(), 1e-12)))

    # ~ token swap (design B only)
    if e.MODEL_TYPE == 'select_predict':
        e.log('token swap...')
        metrics['token_swap'] = {'unit': 'change: mean |change of prediction| / std(y_test)'}
        for name, threshold, part in e.TOKEN_SWAPS:
            swapped = model.token_swap_outputs(graphs_test, threshold, part,
                                               draws=e.FIDELITY_DRAWS, seed=e.SEED)[:, :, 0]
            metrics['token_swap'][name] = {
                'r2': float(np.mean([r2_score(y_test, s) for s in swapped])),
                'change': float(np.abs(swapped - y_pred).mean() / y_test.std()),
            }

    e['metrics'] = metrics
    with open(os.path.join(e.path, 'metrics.json'), 'w') as file:
        json.dump(metrics, file, indent=2)

    # per-molecule values and the weights, so later questions can be answered without retraining
    np.savez_compressed(
        os.path.join(e.path, 'per_graph.npz'),
        test_index=test_index,
        y_test=y_test,
        y_pred=y_pred,
        mask_mass=np.array([imp.sum(axis=0) for imp in importances]),
        num_negative=num_negative,
        num_positive=num_positive,
        fidelity_indices=fidelity_indices,
        readout_deviation=deviations,
    )
    torch.save(model.state_dict(), os.path.join(e.path, 'model.pt'))

    ex = metrics['explanation']
    at = metrics['attribution']
    fid = metrics['input_fidelity']
    e.log(f"R2 {metrics['prediction']['r2']:.3f} | "
          f"AUROC ch0 {ex['channel_0_vs_negative']['auroc']} ch1 {ex['channel_1_vs_positive']['auroc']} | "
          f"attribution pearson {at['pearson']:.3f} sign {at['strong_sign_agreement']:.3f} | "
          f"off/on ch0 {metrics['mixed']['channel_0__off_over_on']} ch1 {metrics['mixed']['channel_1__off_over_on']} | "
          f"fidelity out {fid['outside_mask']:.3f} in {fid['inside_mask']:.3f} truth {fid['outside_motifs']:.3f}")
    for name, value in metrics.get('token_swap', {}).items():
        if isinstance(value, dict):
            e.log(f"token swap {name}: R2 {value['r2']:.3f}, change {value['change']:.3f}")


experiment.run_if_main()
