"""
Mutagenicity variant of the design-B pilot (pilot_megan_select_predict.py): the three arms on the
``mutag`` visual graph dataset, the 6,506 molecules of the Ames mutagenicity benchmark labelled
non-mutagenic (index 0) or mutagenic (index 1). It is the classification counterpart of the ClogP
and logS pilots, on the dataset of vgd_torch__megan__mutagenicity.py.

In classification mode channel k is the evidence for class k. The explanation recipe is that of
vgd_torch__megan__mutagenicity__redesign.py (a constant difference margin of 4.0, mask-only RDT,
polarization 0.1); the optimizer settings are those of the other pilots, so all of them train alike.

The Ames labels come without a per-atom ground truth. The reference for channel 1 is the set of
atoms matched by the general toxicophores of Kazius et al. (J. Med. Chem. 2005, 48, 312), rebuilt
as the SMARTS patterns in ALERTS plus the polycyclic aromatic systems of three or more fused
rings. On this dataset an alert marks 79% of the mutagens and 29% of the other molecules, so it is
a reference, not a truth: deactivating groups and other mechanisms decide the rest. Channel 0 has
no reference at all - being non-mutagenic shows as the absence of an alert, which no atom carries.

    python pilot_megan_select_predict__mutagenicity.py --__DEBUG__=False --__PREFIX__='"megan"' --MODEL_TYPE='"megan"'
    python pilot_megan_select_predict__mutagenicity.py --__DEBUG__=False --__PREFIX__='"sp_gated"' --MODEL_TYPE='"select_predict"'
    python pilot_megan_select_predict__mutagenicity.py --__DEBUG__=False --__PREFIX__='"sp_ungated"' --MODEL_TYPE='"select_predict"' --PREDICTOR_GATING=False

The metrics.json blocks follow the other pilots, measured on P(mutagenic) instead of the
regression output: 'prediction', 'explanation' (channel 1 against the alert atoms and the mask
sizes), 'input_fidelity', 'readout_fidelity' and, for the B arms, 'token_swap'.
"""
import os
import json
import time
import pathlib
import collections
import typing as t

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

from graph_attention_student.torch.data import data_list_from_graphs
from graph_attention_student.torch.megan import Megan
from graph_attention_student.torch.megan_sp import MeganSelectPredict

# == DATA ==

# :param VISUAL_GRAPH_DATASET:
#       Folder of the visual graph dataset. Only the json files are read, including those in
#       chunk subfolders.
VISUAL_GRAPH_DATASET: str = '/media/ssd/.visual_graph_datasets/datasets/mutag'
# :param NUM_TEST:
#       Number of held-out molecules. All other molecules are used for training.
NUM_TEST: int = 1000
# :param SEED:
#       Seed of the split, the model initialization and the perturbations.
SEED: int = 42
# :param ALERTS:
#       SMARTS patterns of the toxicophores. Every atom of a match belongs to the reference of
#       channel 1.
ALERTS: dict = {
    'aromatic nitro': '[a][N+](=O)[O-]',
    'aromatic nitro (uncharged)': '[a]N(=O)=O',
    'aromatic amine': '[a][NX3;H2,$([NH1][CH3]),$(N([CH3])[CH3])]',
    'aromatic hydroxylamine': '[a][NX3][OX2]',
    'aromatic nitroso': '[a][NX2]=O',
    'nitrosamine': '[#7][NX2]=O',
    'alkyl nitrite': '[CX4]O[NX2]=O',
    'epoxide': 'C1OC1',
    'aziridine': 'C1NC1',
    'azide': 'N=[N+]=[N-]',
    'diazo': '[#6]=[N+]=[N-]',
    'triazene': '[NX2]=[NX2][NX3]',
    'aromatic azo': '[a][NX2]=[NX2][a]',
    'unsubstituted heteroatom-bonded heteroatom': '[OX2H1,NX3H2][#7,#8]',
    'aliphatic halide': '[Cl,Br,I][CX4]',
    'carboxylic acid halide': '[Cl,Br,I][CX3]=O',
    'nitrogen or sulfur mustard': '[#7,#16][CX4][CX4][Cl,Br,I]',
    'alkyl sulfonate': '[CX4]O[SX4](=O)(=O)[#6]',
    'alpha,beta-unsaturated aldehyde': '[CX3]=[CX3][CX3H1]=O',
    'diazonium': '[N+]#N',
    'beta-propiolactone': 'O=C1CCO1',
    'aryl hydrazine': '[a][NX3H1][NX3H1]',
}
# :param MIN_FUSED_RINGS:
#       An aromatic ring system of at least this many fused rings is an alert as a whole.
MIN_FUSED_RINGS: int = 3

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

# The selector recipe of the pilots, with the classification settings of the redesign.
UNITS: t.List[int] = [64, 64, 64]
HIDDEN_UNITS: int = 128
PROJECTION_UNITS: t.List[int] = [64, 128]
FINAL_UNITS: t.List[int] = [64, 2]
IMPORTANCE_FACTOR: float = 1.0
IMPORTANCE_OFFSET: float = 0.5
SPARSITY_FACTOR: float = 1.0
EXPLANATION_OBJECTIVE: str = 'difference_margin'
DIFFERENCE_MARGIN_SCALE: float = 4.0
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

EPOCHS: int = 60
BATCH_SIZE: int = 64
LEARNING_RATE: float = 3e-4
# :param NUM_THREADS:
#       CPU threads for torch.
NUM_THREADS: int = 3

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


def alert_atoms(mol: Chem.Mol, patterns: t.List[Chem.Mol], min_fused_rings: int) -> np.ndarray:
    """A boolean array over the atoms of ``mol``, True for every atom of a toxicophore."""
    marked = np.zeros(mol.GetNumAtoms(), dtype=bool)
    for pattern in patterns:
        for match in mol.GetSubstructMatches(pattern):
            marked[list(match)] = True

    # Polycyclic aromatic systems: aromatic rings that share a bond are fused, and each system of
    # at least min_fused_rings rings is marked as a whole.
    rings = [set(ring) for ring in mol.GetRingInfo().AtomRings()
             if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)]
    parent = list(range(len(rings)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 2:
                parent[find(i)] = find(j)
    systems, counts = collections.defaultdict(set), collections.Counter()
    for i, ring in enumerate(rings):
        systems[find(i)] |= ring
        counts[find(i)] += 1
    for root, atoms in systems.items():
        if counts[root] >= min_fused_rings:
            marked[list(atoms)] = True
    return marked


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def auroc(scores: np.ndarray, labels: np.ndarray) -> t.Optional[float]:
    if labels.all() or (~labels).all():
        return None
    return float(roc_auc_score(labels, scores))


def node_stats(importances: t.List[np.ndarray], references: t.List[np.ndarray], channel: int) -> dict:
    """
    Compares one mask channel with the reference atoms, pooled over the nodes of all given
    graphs: AUROC, mean raw importance on and off the reference atoms, and recall / precision at
    0.5.
    """
    if len(importances) == 0:
        return {'num_graphs': 0}
    scores = np.concatenate([imp[:, channel] for imp in importances])
    labels = np.concatenate(references)
    selected = scores >= 0.5
    return {
        'num_graphs': len(importances),
        'auroc': auroc(scores, labels),
        'mean_on_alert': float(scores[labels].mean()) if labels.any() else None,
        'mean_off_alert': float(scores[~labels].mean()) if (~labels).any() else None,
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


def predict_proba(model: Megan, graphs: t.List[dict]) -> np.ndarray:
    """P(mutagenic) for every graph."""
    logits = np.array([r['graph_output'] for r in model.forward_graphs(graphs, batch_size=256)], dtype=float)
    return softmax(logits)[:, 1]


@experiment
def experiment(e: Experiment):
    torch.set_num_threads(e.NUM_THREADS)
    pl.seed_everything(e.SEED, workers=True)
    rng = np.random.default_rng(e.SEED)
    RDLogger.DisableLog('rdApp.*')

    # ~ data
    e.log('loading the molecules and their alert atoms...')
    patterns = [Chem.MolFromSmarts(smarts) for smarts in e.ALERTS.values()]
    paths = sorted(pathlib.Path(e.VISUAL_GRAPH_DATASET).rglob('*.json'))
    graphs, alerts = [], []
    for path in paths:
        with open(path) as file:
            meta = json.load(file)
        graph = meta['graph']
        mol = Chem.MolFromSmiles(meta['smiles'])
        # the alerts are found by RDKit atom index, which has to be the graph's node index
        if mol is None or mol.GetNumAtoms() != len(graph['node_attributes']):
            continue
        graphs.append(graph)
        alerts.append(alert_atoms(mol, patterns, e.MIN_FUSED_RINGS))
    labels = np.array([int(np.argmax(g['graph_labels'])) for g in graphs])
    has_alert = np.array([a.any() for a in alerts])
    e.log(f' * {len(graphs)} of {len(paths)} molecules line up with their SMILES')
    e.log(f' * mutagenic share {labels.mean():.3f}; an alert in {has_alert[labels == 1].mean():.3f} '
          f'of the mutagens and {has_alert[labels == 0].mean():.3f} of the others')

    order = rng.permutation(len(graphs))
    test_index, train_index = order[:e.NUM_TEST], order[e.NUM_TEST:]
    graphs_train = [graphs[i] for i in train_index]
    graphs_test = [graphs[i] for i in test_index]
    alerts_test = [alerts[i] for i in test_index]
    y_test = labels[test_index]
    alert_test = has_alert[test_index]
    e.log(f' * {len(graphs_train)} train / {len(graphs_test)} test molecules')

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
        importance_mode='classification',
        prediction_mode='classification',
        importance_factor=e.IMPORTANCE_FACTOR,
        importance_offset=e.IMPORTANCE_OFFSET,
        sparsity_factor=e.SPARSITY_FACTOR,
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
    logits = np.array([r['graph_output'] for r in results], dtype=float)
    p_test = softmax(logits)[:, 1]
    y_pred = (p_test >= 0.5).astype(int)
    metrics = {
        'model_type': e.MODEL_TYPE,
        'predictor_gating': bool(e.PREDICTOR_GATING),
        'aux_factor': float(e.AUX_FACTOR),
        'num_parameters': int(num_parameters),
        'train_seconds': float(train_seconds),
        'prediction': {
            'accuracy': float((y_pred == y_test).mean()),
            'auroc': float(roc_auc_score(y_test, p_test)),
            # the toxicophores on their own as a classifier, for scale
            'accuracy_alert_rule': float((alert_test == (y_test == 1)).mean()),
        },
    }
    if 'graph_output_selector' in results[0]:
        p_selector = softmax(np.array([r['graph_output_selector'] for r in results], dtype=float))[:, 1]
        metrics['prediction']['accuracy_selector_head'] = float(((p_selector >= 0.5) == (y_test == 1)).mean())
        metrics['prediction']['auroc_selector_head'] = float(roc_auc_score(y_test, p_selector))

    # importances: raw node masks (V, 2); channel k is the evidence for class k
    importances = [np.asarray(r['node_importance'], dtype=float) for r in results]

    def subset(selection):
        indices = np.where(selection)[0]
        return [importances[i] for i in indices], [alerts_test[i] for i in indices]

    mutagen = y_test == 1
    correct = y_pred == y_test
    metrics['explanation'] = {
        # channel 1 against the alert atoms of the mutagens that carry one
        'channel_1_vs_alerts': node_stats(*subset(mutagen & alert_test), 1),
        # The same atoms in the non-mutagens that carry an alert. A channel that reports the
        # alert as such marks it here too; one that has learned the label leaves it out.
        'channel_1_vs_alerts__non_mutagenic': node_stats(*subset(~mutagen & alert_test), 1),
        # the same two groups, split by the prediction instead of the label
        'channel_1_vs_alerts__predicted_mutagenic': node_stats(*subset((y_pred == 1) & alert_test), 1),
        'channel_1_vs_alerts__predicted_non_mutagenic': node_stats(*subset((y_pred == 0) & alert_test), 1),
        'mask_size': {
            f'class_{c}': {f'channel_{k}': float(np.mean([(importances[i][:, k] >= 0.5).sum()
                                                          for i in np.where(y_test == c)[0]]))
                           for k in range(2)}
            for c in range(2)
        },
        # share of a molecule's atoms marked in the channel of its true class
        'mask_share_true_channel': float(np.mean([(importances[i][:, y_test[i]] >= 0.5).mean()
                                                  for i in range(len(importances))])),
        # correctly classified molecules whose true-class channel marks no atom at 0.5
        'empty_true_channel_correct': float(np.mean([not (importances[i][:, y_test[i]] >= 0.5).any()
                                                     for i in np.where(correct)[0]])),
        'alert_size_mutagens': float(np.mean([alerts_test[i].sum() for i in np.where(mutagen & alert_test)[0]])),
    }
    explanation = metrics['explanation']
    for suffix, (on_key, off_key) in {
        'label': ('channel_1_vs_alerts', 'channel_1_vs_alerts__non_mutagenic'),
        'prediction': ('channel_1_vs_alerts__predicted_mutagenic', 'channel_1_vs_alerts__predicted_non_mutagenic'),
    }.items():
        on = explanation[on_key].get('mean_on_alert')
        off = explanation[off_key].get('mean_on_alert')
        explanation[f'channel_1__off_over_on__{suffix}'] = float(off / on) if (on and off is not None) else None

    # ~ input-level fidelity
    e.log('perturbation fidelity...')
    fidelity_indices = np.arange(min(e.NUM_FIDELITY, len(graphs_test)))
    pool = np.concatenate([np.asarray(g['node_attributes'], dtype=float) for g in graphs_test], axis=0)
    # 'outside_alerts' only exists for molecules with an alert; 'outside_mask_alert_subset' is
    # 'outside_mask' on those same molecules, for a direct comparison
    conditions = ['outside_mask', 'inside_mask', 'random_same_count', 'outside_alerts', 'outside_mask_alert_subset']
    changes = {name: [] for name in conditions}
    flips = {name: [] for name in conditions}
    for _ in range(e.FIDELITY_DRAWS):
        variants = {name: [] for name in conditions}
        owners = {name: [] for name in conditions}
        for i in fidelity_indices:
            graph = graphs_test[i]
            inside = importances[i].max(axis=1) >= 0.5
            random = np.zeros(len(inside), dtype=bool)
            random[rng.choice(len(inside), size=int((~inside).sum()), replace=False)] = True
            for name, nodes in [('outside_mask', ~inside), ('inside_mask', inside), ('random_same_count', random)]:
                variants[name].append(perturbed(graph, nodes, pool, rng))
                owners[name].append(i)
            if alerts_test[i].any():
                for name, nodes in [('outside_alerts', ~alerts_test[i]), ('outside_mask_alert_subset', ~inside)]:
                    variants[name].append(perturbed(graph, nodes, pool, rng))
                    owners[name].append(i)
        for name, graphs_variant in variants.items():
            if not graphs_variant:
                continue
            p = predict_proba(model, graphs_variant)
            owner = np.array(owners[name])
            changes[name].append(np.abs(p - p_test[owner]))
            flips[name].append((p >= 0.5).astype(int) != y_pred[owner])
    metrics['input_fidelity'] = {
        name: {'change': float(np.mean(np.concatenate(changes[name]))),
               'flip_rate': float(np.mean(np.concatenate(flips[name])))}
        for name in conditions if changes[name]
    }
    metrics['input_fidelity']['unit'] = ('change: mean |change of P(mutagenic)|; '
                                         'flip_rate: share of predicted classes that change')

    # ~ readout-level fidelity
    # deviations: (B, O, K), the output minus the output with channel k masked out. Its effect on
    # the logit margin of the mutagenic class has to be positive for channel 1 and negative for
    # channel 0; signed flips channel 0 so that "correct" is positive for both.
    deviations = model.leave_one_out_deviations([graphs_test[i] for i in fidelity_indices])
    margin_effect = deviations[:, 1, :] - deviations[:, 0, :]
    signed = np.stack([-margin_effect[:, 0], margin_effect[:, 1]], axis=1)
    nonempty = np.stack([importances[i].max(axis=0) >= 0.5 for i in fidelity_indices])
    metrics['readout_fidelity'] = {}
    for k in range(2):
        values = signed[:, k]
        metrics['readout_fidelity'].update({
            f'channel_{k}_mean': float(values.mean()),
            f'channel_{k}_sign_ok': float(np.mean(values >= 0)),
            f'channel_{k}_sign_ok_nonempty': (float(np.mean(values[nonempty[:, k]] >= 0))
                                              if nonempty[:, k].any() else None),
            f'channel_{k}_sign_ok_weighted': float(np.abs(values[values >= 0]).sum()
                                                   / max(np.abs(values).sum(), 1e-12)),
        })

    # ~ token swap (design B only): the selector pass stays as it is, while the predictor tokens of
    # the atoms outside the explanation are exchanged with those of such atoms in other molecules.
    # Whatever the prediction loses was read from atoms the explanation does not show.
    if e.MODEL_TYPE == 'select_predict':
        e.log('token swap...')
        metrics['token_swap'] = {'unit': metrics['input_fidelity']['unit']}
        for name, threshold, part in e.TOKEN_SWAPS:
            swapped = model.token_swap_outputs(graphs_test, threshold, part, draws=e.FIDELITY_DRAWS, seed=e.SEED)
            # p_swapped: (draws, N)
            p_swapped = softmax(swapped)[..., 1]
            metrics['token_swap'][name] = {
                'accuracy': float(np.mean([((p >= 0.5) == mutagen).mean() for p in p_swapped])),
                'auroc': float(np.mean([roc_auc_score(y_test, p) for p in p_swapped])),
                'change': float(np.abs(p_swapped - p_test).mean()),
                'flip_rate': float(np.mean((p_swapped >= 0.5).astype(int) != y_pred)),
            }

    e['metrics'] = metrics
    with open(os.path.join(e.path, 'metrics.json'), 'w') as file:
        json.dump(metrics, file, indent=2)

    # per-molecule values and the weights, so later questions can be answered without retraining
    np.savez_compressed(
        os.path.join(e.path, 'per_graph.npz'),
        test_index=test_index,
        y_test=y_test,
        logits=logits,
        p_test=p_test,
        mask_mass=np.array([imp.sum(axis=0) for imp in importances]),
        num_alert_atoms=np.array([a.sum() for a in alerts_test]),
        fidelity_indices=fidelity_indices,
        readout_deviation=deviations,
    )
    torch.save(model.state_dict(), os.path.join(e.path, 'model.pt'))

    pr = metrics['prediction']
    fid = metrics['input_fidelity']
    e.log(f"accuracy {pr['accuracy']:.3f} AUROC {pr['auroc']:.3f} | "
          f"ch1 vs alerts AUROC {explanation['channel_1_vs_alerts']['auroc']} | "
          f"off/on by label {explanation['channel_1__off_over_on__label']} | "
          f"fidelity out {fid['outside_mask']['change']:.3f} in {fid['inside_mask']['change']:.3f}")
    for name, value in metrics.get('token_swap', {}).items():
        if isinstance(value, dict):
            e.log(f"token swap {name}: accuracy {value['accuracy']:.3f}, change {value['change']:.3f}, "
                  f"flips {value['flip_rate']:.3f}")


experiment.run_if_main()
