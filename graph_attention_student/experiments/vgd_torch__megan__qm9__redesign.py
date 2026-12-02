"""
MEGAN on QM9 isotropic polarizability (alpha, Bohr^3) with the redesigned explanation loss, phase 1.

Alpha is close to a sum over atoms: the counts of C, H, N, O and F alone explain R2 0.88 of it (MLP; 0.87 linear),
and the heavy-atom count alone only 0.30. So the confound is composition, as the volume was for solubility. The
dataset copy (qm9_offchannel/prepare_data.py) carries three labels per molecule:

    0  alpha                        (the 'normal' target)
    1  alpha - baseline             (the 'residual' target)
    2  baseline                     (an MLP on the element counts, fitted without the test molecules)

TARGET_INDEX selects the label. With the residual target, red and blue say what a group does beyond what the
composition predicts (conjugation, lone pairs, rings), the same question as on solubility.

Phase 1 runs on a fixed random subsample of 25,000 molecules with a fixed test set of 2,500 of them that phase 2
reuses on the full set. Hydrogens are no separate atoms in these graphs: they enter as a feature of the heavy
atom, so their contribution can only be credited to the carbon, nitrogen or oxygen they sit on. The arms differ in
the target, the margin scale, and use subset fidelity 5 with off-channel weight 0.5 (the setting chosen on the
other datasets). Architecture as in vgd_torch__megan__tadf__redesign.py; the margin does not transfer between
datasets, so it is swept.
"""
import pathlib
import typing as t

import numpy as np
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

PATH = pathlib.Path(__file__).parent.absolute()

VISUAL_GRAPH_DATASET: str = '/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k'
DATASET_TYPE: str = 'regression'
TEST_INDICES_PATH: str = str(PATH / 'qm9_offchannel' / 'test_indices.json')
NUM_VAL: int = 2500
NUM_EXAMPLES: int = 25
USE_BOOTSTRAPPING: bool = False
# :param TARGET_INDEX: 0 = alpha, 1 = alpha minus the composition baseline.
TARGET_INDEX: int = 1
TARGET_NAMES: t.Dict[int, str] = {0: 'polarizability'}

UNITS: t.List[int] = [128, 128, 128]
HIDDEN_UNITS: int = 128
IMPORTANCE_UNITS: t.List[int] = []
PROJECTION_UNITS: t.List[int] = [64, 128]
FINAL_UNITS: t.List[int] = [128, 64, 1]
NUM_CHANNELS: int = 2
IMPORTANCE_FACTOR: float = 1.0
IMPORTANCE_OFFSET: float = 1.0
FIDELITY_FACTOR: float = 0.1
NORMALIZE_EMBEDDING: bool = False
ATTENTION_AGGREGATION: str = 'max'
CONTRASTIVE_FACTOR: float = 0.0
TRAIN_MVE: bool = False
BATCH_SIZE: int = 64
LEARNING_RATE = 1e-5
EPOCHS: int = 100
DO_CLUSTERING: bool = False

EXPLANATION_OBJECTIVE: str = 'difference_margin'
DIFFERENCE_MARGIN_SCALE: float = 2.0
REGRESSION_MARGIN: float = 0.1
RDT_FACTOR: float = 1.0
RDT_MASK_ONLY: bool = True
RDT_USE_RAW: bool = True
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
RDT_SAMPLES: int = 1
POLAR_FACTOR: float = 0.3
SPREAD_FACTOR: float = 0.5
SPARSITY_FACTOR: float = 1.0
FIDELITY_SUBSET_FACTOR: float = 5.0
FIDELITY_SUBSET_FRACTION: float = 0.15
OFF_CHANNEL_FACTOR: float = 0.5

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)


@experiment.hook('target_from_metadata', default=False, replace=True)
def target_from_metadata(e: Experiment, index: int, metadata: dict, **kwargs) -> np.ndarray:
    """The label selected by TARGET_INDEX of the element's label vector [alpha, residual, baseline]."""
    return np.asarray(metadata['graph']['graph_labels'][e.TARGET_INDEX:e.TARGET_INDEX + 1], dtype=float)


@experiment.testing
def testing(e: Experiment):
    e.log('TESTING MODE')
    e.EPOCHS = 2
    e.NUM_EXAMPLES = 10


experiment.run_if_main()
