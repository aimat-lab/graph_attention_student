"""
MEGAN logP regression on the DeFoG-REPRESENTABLE zinc64k molecules.

Why this exists. The original zinc64k MEGAN (vgd_torch__megan__zinc64k) was trained on the
molecules as ZINC stores them: 32.6% carry a formal charge and 58.5% stereo marks, neither of
which DeFoG's graphs can express (atoms are encoded by symbol, bonds by order). Of the 42
concepts clustered from that model, 16 are defined by formal charge and have no core member
among any molecule DeFoG can generate, so a concept adapter could never reach them.

So the data here is each zinc64k molecule AS DeFOG DECODES IT -- neutral, no stereo -- written
by defog-megan/data/zinc64k_defog.csv (65,434 unique canonical SMILES). The target is RDKit
Crippen logP recomputed on that decoded molecule, so the property stays an exact function of
the graph the generator produces. The only formal charges left are nitro groups, which the
decoder writes [N+](=O)O (4.8% of rows).

The recipe is the AqSolDB v2 one (train_model__megan__aqsoldb_v2, all four arms PASS the
self-check under the current code), with only the dataset-size items scaled: 50 epochs
instead of 250 (65k molecules instead of 9k, ~1.5x the optimiser steps) at the same batch
size. It is NOT the original zinc64k recipe: the explanation objective was redesigned on
2026-08-15 (margin, RDT, polarization, spread), after that model was trained, and one of its
settings changed meaning (CONTRASTIVE_WARMUP_EPOCHS was an epoch count then, and is a
fraction of EPOCHS now: copying 25 would have ramped the contrastive loss over 1,250 epochs).
IMPORTANCE_OFFSET is the swept knob -- see the _oXX arms.

Run (smoke):  CUDA_VISIBLE_DEVICES="" python train_model__megan__zinc64k_defog.py
"""
import typing as t
from typing import List, Optional

from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# == DATASET (CSV) ==
# :param CSV_FILE_PATH: overridden on the cluster with --CSV_FILE_PATH.
CSV_FILE_PATH: str = '/media/ssd2/Programming/defog-megan/data/zinc64k_defog.csv'
VALUE_COLUMN_NAME: str = 'smiles'
TARGET_COLUMN_NAMES: List[str] = ['logp']
DATASET_TYPE: str = 'regression'
NUM_CLASSES: Optional[int] = None
NUM_TEST: t.Union[int, float] = 1000
NUM_VAL: t.Union[int, float] = 0.1
TARGET_NAMES: t.Dict[int, str] = {0: 'logP'}

# == CHANNELS ==
NUM_CHANNELS: int = 2
CHANNEL_INFOS: dict = {
    0: {'name': 'decreases logP', 'color': 'lightskyblue'},
    1: {'name': 'increases logP', 'color': 'lightcoral'},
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

# == CONTRASTIVE (as AqSolDB v2) ==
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
EPOCHS: int = 50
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
