"""
MEGAN logS regression on AqSolDB with three objectives that differ in how molecular size enters.

This file holds everything the three arms share; each arm only sets which column is the target
(TARGET_COLUMN_NAMES) and how a prediction maps back to logS (TARGET_MODE):

    __normal           logs          predict logS directly
    __per_volume       logs_per_vx   predict logS / V, V = McGowan volume in 100 cm^3/mol
    __residual         residual      predict logS - MLP(V), MLP = size-only baseline fit on train

The data is aqsoldb_size/data/aqsoldb_size.csv (aqsoldb_size/compute_mcgowan.py, then
aqsoldb_size/prepare_data.py): ChemMatData AqSolDB, deduplicated by InChIKey and then by the graph
MEGAN sees (its featurization has bond E/Z stereo but no atom chirality), 8,623 molecules. The split
(1000 test, 10% of the rest validation) is fixed in aqsoldb_size/data/split.json and read by the
train_test_split hook below, so all three arms see identical molecules and the size-only MLP was fit
on exactly the training molecules of the split.

The recipe is the rdt_port configuration that PASSed the diagnostic on AqSolDB
(vgd_torch__megan__aqsoldb__rdt_port, 150 epochs at batch size 32, about 32k optimiser steps here as
there): architecture, contrastive settings, difference-margin objective at scale 8.0, RDT 1.0 on the
raw mask, polarization 0.3, spread 0.5 and regression margin 0.1. Those knobs are deliberately
identical across the arms. DIFFERENCE_MARGIN_SCALE in particular does NOT transfer between targets
(the changelog of 1.6.0 says so), so read the Margin Satisfied panel of each arm before comparing
explanation quality. The one translation from the VGD pipeline: CONTRASTIVE_WARMUP_EPOCHS is an
absolute epoch count there (25) and a fraction of EPOCHS here (25 / 150).

After the normal evaluation, evaluate_logs_scale writes logs_scale_metrics.json: R2 / MAE / RMSE of
the arm's prediction mapped back to logS, for validation and test, next to the same numbers on the
arm's own target. The diagnostic report (report.json / report_test.json) is, as always, computed on
the arm's own target scale.

Run (smoke):  CUDA_VISIBLE_DEVICES="" python train_model__megan__aqsoldb_size__normal.py
"""
import json
import typing as t
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# == DATASET (CSV) ==
# :param CSV_FILE_PATH: written by aqsoldb_size/prepare_data.py.
CSV_FILE_PATH: str = str(folder_path(__file__) / 'aqsoldb_size' / 'data' / 'aqsoldb_size.csv')
# :param SPLIT_PATH: the train / val / test indices (values of the CSV's index column) shared by
#       all arms, written by aqsoldb_size/prepare_data.py.
SPLIT_PATH: str = str(folder_path(__file__) / 'aqsoldb_size' / 'data' / 'split.json')
VALUE_COLUMN_NAME: str = 'smiles'
INDEX_COLUMN_NAME: Optional[str] = 'index'
# :param TARGET_COLUMN_NAMES: overridden by the arms: logs / logs_per_vx / residual.
TARGET_COLUMN_NAMES: List[str] = ['logs']
# :param TARGET_MODE: how the arm's prediction maps back to logS: 'logs' (identity),
#       'per_volume' (prediction * vx) or 'residual' (prediction + size_mlp).
TARGET_MODE: str = 'logs'
DATASET_TYPE: str = 'regression'
NUM_CLASSES: Optional[int] = None
# == GRAPH-LEVEL INPUT ==
# :param GRAPH_ATTR_COLUMNS: CSV columns fed to the model as graph-level inputs, standardised with the
#       mean and std of the training split (written to graph_attr_stats.json). Empty: the original model.
GRAPH_ATTR_COLUMNS: List[str] = []
# :param GRAPH_ATTR_DIM: must equal len(GRAPH_ATTR_COLUMNS); a parameter of its own because the
#       model constructor of the base experiment looks it up by name.
GRAPH_ATTR_DIM: int = 0
# :param GRAPH_ATTR_MODE: 'concat' (appended to the input of the final dense layers) or 'offset'
#       (an additive size-only path). See Megan.graph_attr_mode.
GRAPH_ATTR_MODE: str = 'concat'
# Both are informational only: the split is read from SPLIT_PATH.
NUM_TEST: t.Union[int, float] = 1000
NUM_VAL: t.Union[int, float] = 0.1
TARGET_NAMES: t.Dict[int, str] = {0: 'logS'}
NUM_EXAMPLES: int = 25
USE_BOOTSTRAPPING: bool = False

# == CHANNELS ==
NUM_CHANNELS: int = 2
CHANNEL_INFOS: dict = {
    0: {'name': 'decreases solubility', 'color': 'lightskyblue'},
    1: {'name': 'increases solubility', 'color': 'lightcoral'},
}

# == ARCHITECTURE (rdt_port) ==
UNITS: List[int] = [128, 128, 128]
HIDDEN_UNITS: int = 128
IMPORTANCE_UNITS: List[int] = []
PROJECTION_UNITS: List[int] = [64, 128]
FINAL_UNITS: List[int] = [128, 64, 1]

# == EXPLANATION OBJECTIVE (rdt_port) ==
EXPLANATION_OBJECTIVE: str = 'difference_margin'
# :param DIFFERENCE_MARGIN_SCALE: calibrated for logS on this dataset in rdt_port (about half of
#       the graphs satisfy it); NOT recalibrated for the other targets, see the module docstring.
DIFFERENCE_MARGIN_SCALE: float = 8.0
RDT_FACTOR: float = 1.0
RDT_MASK_ONLY: bool = True
RDT_USE_RAW: bool = True
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
RDT_SAMPLES: int = 1
# :param FIDELITY_SUBSET_FACTOR: weight of the subset fidelity term (switch a random part of one channel off:
#       the prediction has to move against that channel's direction). 0 = off, the behaviour of every arm
#       before the off-channel work.
FIDELITY_SUBSET_FACTOR: float = 0.0
# :param FIDELITY_SUBSET_FRACTION: probability with which an atom is part of the switched-off subset.
FIDELITY_SUBSET_FRACTION: float = 0.15
# :param OFF_CHANNEL_FACTOR: weight of the off-channel exclusivity term of the difference-margin objective.
#       1 = the original behaviour.
OFF_CHANNEL_FACTOR: float = 1.0
POLAR_FACTOR: float = 0.3
SPREAD_FACTOR: float = 0.5
IMPORTANCE_OFFSET: float = 1.0
IMPORTANCE_FACTOR: float = 1.0
SPARSITY_FACTOR: float = 1.0
FIDELITY_FACTOR: float = 0.1
REGRESSION_REFERENCE: Optional[float] = 0.0
REGRESSION_MARGIN: Optional[float] = 0.1
PREDICTION_FACTOR: float = 1.0
NORMALIZE_EMBEDDING: bool = True
ATTENTION_AGGREGATION: str = 'max'
UNIFORMITY_FACTOR: float = 0.0

# == CONTRASTIVE (rdt_port) ==
CONTRASTIVE_FACTOR: float = 1.0
CONTRASTIVE_NOISE: float = 0.1
CONTRASTIVE_TEMP: float = 1.0
CONTRASTIVE_BETA: float = 1.0
CONTRASTIVE_TAU: float = 0.1
CONTRASTIVE_QUEUE_SIZE: int = 4096
CONTRASTIVE_MOMENTUM: float = 0.999
CONTRASTIVE_DETACH_IMPORTANCE: bool = True
# :param CONTRASTIVE_WARMUP_EPOCHS: a FRACTION of EPOCHS here; 25 / 150 = the 25 epochs of rdt_port.
CONTRASTIVE_WARMUP_EPOCHS: float = 25 / 150

# == TRAINING (rdt_port) ==
EPOCHS: int = 150
BATCH_SIZE: int = 32
LEARNING_RATE: float = 1e-5
LR_SCHEDULER: Optional[str] = 'cyclic'
SEED: int = 42

DO_CLUSTERING: bool = False
TRACK_EMBEDDING_HEALTH: bool = False
TRACK_EMBEDDING_UNIFORMITY: bool = False
TRACK_EMBEDDING_TARGET_ALIGNMENT: bool = False
TRACK_EMBEDDING_PROJECTIONS: bool = False

# Keep __DEBUG__ = True: results land in .../<namespace>/debug/, where the report.json paths of the
# diagnostic step expect them. Each arm has its own namespace.
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)


@experiment.hook('train_test_split', default=False, replace=True)
def train_test_split(e: Experiment,
                     indices: t.List[int],
                     index_data_map: dict,
                     ) -> t.Tuple[t.List[int], t.List[int], t.List[int]]:
    """
    Read the fixed split from SPLIT_PATH instead of sampling one, so that every arm sees the same
    molecules and the size-only MLP never saw a validation or test molecule.
    """
    with open(e.SPLIT_PATH) as file:
        split = json.load(file)

    present = set(indices)
    train, val, test = split['train'], split['val'], split['test']
    missing = [i for i in train + val + test if i not in present]
    assert not missing, f'{len(missing)} split indices are not in the loaded dataset: {missing[:10]}'
    assert len(present) == len(train) + len(val) + len(test), (
        f'the dataset has {len(present)} elements but the split covers {len(train) + len(val) + len(test)}: '
        f'the loader dropped or the split omitted molecules'
    )
    e.log(f'using the fixed split from {e.SPLIT_PATH}')
    return list(train), list(val), list(test)


@experiment.hook('after_dataset', default=False, replace=True)
def attach_graph_attributes(e: Experiment, index_data_map: dict) -> None:
    """
    Attach the GRAPH_ATTR_COLUMNS of the CSV to every graph as its graph-level input features,
    standardised with the training split only (the same statistics are written next to the results
    so that analysis scripts can rebuild the inputs).
    """
    if not e.GRAPH_ATTR_COLUMNS:
        return
    assert e.GRAPH_ATTR_DIM == len(e.GRAPH_ATTR_COLUMNS), 'GRAPH_ATTR_DIM must match GRAPH_ATTR_COLUMNS'

    columns = list(e.GRAPH_ATTR_COLUMNS)
    df = pd.read_csv(e.CSV_FILE_PATH).set_index('index')
    with open(e.SPLIT_PATH) as file:
        train = json.load(file)['train']
    mean = df.loc[train, columns].mean().to_numpy()
    std = df.loc[train, columns].std().to_numpy()

    for index, data in index_data_map.items():
        z = (df.loc[index, columns].to_numpy(dtype=float) - mean) / std
        data['metadata']['graph']['graph_attributes'] = z.astype(np.float32)

    e.commit_json('graph_attr_stats.json', {
        'columns': columns, 'mean': mean.tolist(), 'std': std.tolist(), 'mode': e.GRAPH_ATTR_MODE,
    })
    e.log(f'attached graph-level inputs {columns} (mode {e.GRAPH_ATTR_MODE}) to {len(index_data_map)} graphs')


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'n': int(len(y_true)),
    }


@experiment.hook('evaluate_model', default=False, replace=False)
def evaluate_logs_scale(e: Experiment,
                        model,
                        trainer,
                        index_data_map: dict,
                        train_indices: t.List[int],
                        test_indices: t.List[int],
                        ) -> None:
    """
    Map the arm's predictions back to logS and write R2 / MAE / RMSE on that scale, for validation
    and test, next to the same numbers on the arm's own target (logs_scale_metrics.json).
    """
    df = pd.read_csv(e.CSV_FILE_PATH).set_index('index')
    own_column = e.TARGET_COLUMN_NAMES[0]

    result = {'target_mode': e.TARGET_MODE, 'target_column': own_column}
    for name, indices in [('val', list(e['indices/val'])), ('test', list(test_indices))]:
        graphs = [index_data_map[i]['metadata']['graph'] for i in indices]
        pred = np.asarray(model.predict_graphs(graphs)).reshape(len(indices), -1)[:, 0]
        rows = df.loc[indices]

        if e.TARGET_MODE == 'logs':
            logs_pred = pred
        elif e.TARGET_MODE == 'per_volume':
            logs_pred = pred * rows['vx'].to_numpy()
        elif e.TARGET_MODE == 'residual':
            logs_pred = pred + rows['size_mlp'].to_numpy()
        else:
            raise ValueError(f'unknown TARGET_MODE {e.TARGET_MODE!r}')

        result[name] = {
            'logs_scale': _regression_metrics(rows['logs'].to_numpy(), logs_pred),
            'own_target': _regression_metrics(rows[own_column].to_numpy(), pred),
        }
        e.log(f'[{name.upper()}] logS-scale: {result[name]["logs_scale"]}')
        e.log(f'[{name.upper()}] own target ({own_column}): {result[name]["own_target"]}')

    e.commit_json('logs_scale_metrics.json', result)


@experiment.testing
def testing(e: Experiment):
    e.EPOCHS = 3
    e.NUM_EXAMPLES = 8


experiment.run_if_main()
