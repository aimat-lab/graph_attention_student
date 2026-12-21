"""
MEGAN logS regression on the DeFoG-REPRESENTABLE AqSolDB molecules (the solubility rung).

Why this exists. The molecular base can express neutral graphs only (atoms by symbol, bonds by
order, no charge or stereo) and at most 38 heavy atoms. Of the 9,268 molecules in the AqSolDB
visual graph dataset, 8,890 survive its encoding unchanged and fit; the others have atoms outside
its vocabulary (131), more than 38 heavy atoms (192) or a group the encoding changes, mostly nitro
(55). A concept vocabulary clustered from a MEGAN that saw those molecules would contain concepts
no generated graph can reach, as it did for logP (16 of 42), so this model is trained on the
representable molecules only.

The data is data/aqsoldb_defog.csv (defog-megan, written by scripts/prepare_aqsoldb_defog.py):
each molecule as the decoder writes it, 7,626 distinct graphs; where stereoisomers collapse onto
one graph their logS values are averaged (the mean spread of those groups is 0.08 log units,
seven groups exceed 1.0). Unlike Crippen logP the target is NOT a function of the graph one can
recompute: it is the measured logS (log10 mol/L), and this model is a learned approximation of
it, which is why every number graded by it in the paper is called model-graded.

The recipe is the AqSolDB v2 one (train_model__megan__aqsoldb_v2, all four arms PASS) with the
current contrastive settings (as train_model__megan__zinc64k_defog) and only the dataset-size
items rescaled: 750 test and 400 validation molecules instead of 1000 and 500, and 320 epochs so
that the number of optimiser steps (~32k) matches v2's (131 steps x 250 epochs). IMPORTANCE_OFFSET
is the swept knob -- see the _oXX arms.

Run (smoke):  CUDA_VISIBLE_DEVICES="" python train_model__megan__aqsoldb_defog.py
"""
import typing as t
from typing import List, Optional

from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# == DATASET (CSV) ==
# :param CSV_FILE_PATH: overridden on the cluster with --CSV_FILE_PATH.
CSV_FILE_PATH: str = '/media/ssd2/Programming/defog-megan/data/aqsoldb_defog.csv'
VALUE_COLUMN_NAME: str = 'smiles'
TARGET_COLUMN_NAMES: List[str] = ['logs']
DATASET_TYPE: str = 'regression'
NUM_CLASSES: Optional[int] = None
NUM_TEST: t.Union[int, float] = 750
NUM_VAL: t.Union[int, float] = 400
TARGET_NAMES: t.Dict[int, str] = {0: 'logS'}
NUM_EXAMPLES: int = 25
USE_BOOTSTRAPPING: bool = False

# == CHANNELS ==
NUM_CHANNELS: int = 2
CHANNEL_INFOS: dict = {
    0: {'name': 'decreases solubility', 'color': 'lightskyblue'},
    1: {'name': 'increases solubility', 'color': 'lightcoral'},
}

# == ARCHITECTURE (as AqSolDB v2) ==
UNITS: List[int] = [128, 128, 128]
HIDDEN_UNITS: int = 128
IMPORTANCE_UNITS: List[int] = []
PROJECTION_UNITS: List[int] = [64, 128]
FINAL_UNITS: List[int] = [128, 64, 1]

# == EXPLANATION KNOBS ==
# :param IMPORTANCE_OFFSET: the swept knob (0.6 / 0.8 / 1.0 / 1.2 in the _oXX arms).
IMPORTANCE_OFFSET: float = 1.0
IMPORTANCE_FACTOR: float = 1.0
REGRESSION_MARGIN: float = 0.0
ATTENTION_AGGREGATION: str = 'max'
FIDELITY_FACTOR: float = 0.1
SPARSITY_FACTOR: float = 1.0
PREDICTION_FACTOR: float = 1.0
UNIFORMITY_FACTOR: float = 0.0

# == CONTRASTIVE (as AqSolDB v2, current settings) ==
CONTRASTIVE_FACTOR: float = 1.0
CONTRASTIVE_NOISE: float = 0.1
CONTRASTIVE_TEMP: float = 0.5
CONTRASTIVE_BETA: float = 0.1
CONTRASTIVE_TAU: float = 0.1
CONTRASTIVE_QUEUE_SIZE: int = 4096
CONTRASTIVE_MOMENTUM: float = 0.999
CONTRASTIVE_DETACH_IMPORTANCE: bool = True
# :param CONTRASTIVE_WARMUP_EPOCHS: a FRACTION of EPOCHS (0.5 = ramp over the first half).
CONTRASTIVE_WARMUP_EPOCHS: float = 0.5

# == TRAINING ==
EPOCHS: int = 320
BATCH_SIZE: int = 64
LEARNING_RATE: float = 1e-5
LR_SCHEDULER: Optional[str] = 'cyclic'
SEED: int = 42

DO_CLUSTERING: bool = False
TRACK_EMBEDDING_HEALTH: bool = False
TRACK_EMBEDDING_UNIFORMITY: bool = False
TRACK_EMBEDDING_TARGET_ALIGNMENT: bool = False
TRACK_EMBEDDING_PROJECTIONS: bool = False

# Keep __DEBUG__ = True: results land in .../<namespace>/debug/, where the report.json paths
# of the diagnostic step expect them. Each arm has its own namespace.
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)


@experiment.testing
def testing(e: Experiment):
    e.EPOCHS = 3
    e.NUM_EXAMPLES = 8


experiment.run_if_main()
