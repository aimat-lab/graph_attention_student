"""
MEGAN mutagenicity classification on the Ames molecules the CHARGE-AWARE base can represent.

Why this exists. The real-world mutagenicity rung (Experiment 5b) generates molecules with a base whose
vocabulary has charged atom classes (N+, O-, N-), so nitro, azide and N-oxide groups are expressible. The
concept vocabulary must come from a MEGAN that saw exactly the molecules the generator can produce, as for logP
and logS: a concept defined by an element or a group outside the vocabulary could never be reached.

The data is data/ames_defog.csv (defog-megan, written by scripts/prepare_ames_defog.py): 6,301 distinct graphs of
the 6,506 in the `mutag` visual graph dataset (96.9% survive; 2.5% have more than 38 heavy atoms). label 1 =
mutagenic (54.3%). Two channels = the two classes. The recipe is the validated classification form of the
redesigned explanation objective (vgd_torch__megan__mutagenicity__redesign: difference margin 4.0, RDT fidelity,
polarisation, spread; accuracy 0.867 at 100 epochs there) with the current contrastive settings, on the CSV path.
IMPORTANCE_OFFSET is the swept knob -- see the _oXX arms. Read the diagnostic knowing that fidelity_sign is
expected to FAIL on channel 0 (non-mutagenic has no structural signature to mask out), as documented in the
redesign file.

Run (smoke):  CUDA_VISIBLE_DEVICES="" python train_model__megan__ames_defog.py
"""
import typing as t
from typing import List, Optional

from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# == DATASET (CSV) ==
# :param CSV_FILE_PATH: overridden on the cluster with --CSV_FILE_PATH.
CSV_FILE_PATH: str = '/media/ssd2/Programming/defog-megan/data/ames_defog.csv'
VALUE_COLUMN_NAME: str = 'smiles'
TARGET_COLUMN_NAMES: List[str] = ['label']
DATASET_TYPE: str = 'classification'
NUM_CLASSES: Optional[int] = 2
NUM_TEST: t.Union[int, float] = 600
NUM_VAL: t.Union[int, float] = 400
TARGET_NAMES: t.Dict[int, str] = {0: 'non-mutagenic', 1: 'mutagenic'}
NUM_EXAMPLES: int = 25
USE_BOOTSTRAPPING: bool = False

# == CHANNELS ==
NUM_CHANNELS: int = 2
CHANNEL_INFOS: dict = {
    0: {'name': 'non-mutagenic', 'color': 'lightskyblue'},
    1: {'name': 'mutagenic', 'color': 'lightcoral'},
}

# == ARCHITECTURE ==
UNITS: List[int] = [128, 128, 128]
HIDDEN_UNITS: int = 128
IMPORTANCE_UNITS: List[int] = []
PROJECTION_UNITS: List[int] = [64, 128]
FINAL_UNITS: List[int] = [128, 64, 2]

# == EXPLANATION KNOBS (classification form of the redesigned objective) ==
# :param IMPORTANCE_OFFSET: the swept knob (0.3 / 0.5 / 0.7 / 0.9 in the _oXX arms; 0.5 was the earlier setting).
IMPORTANCE_OFFSET: float = 0.5
IMPORTANCE_FACTOR: float = 1.0
ATTENTION_AGGREGATION: str = 'max'
FIDELITY_FACTOR: float = 0.1
SPARSITY_FACTOR: float = 1.0
PREDICTION_FACTOR: float = 1.0
UNIFORMITY_FACTOR: float = 0.0
EXPLANATION_OBJECTIVE: str = 'difference_margin'
DIFFERENCE_MARGIN_SCALE: float = 4.0
RDT_FACTOR: float = 1.0
RDT_MASK_ONLY: bool = True
RDT_USE_RAW: bool = True
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
RDT_SAMPLES: int = 1
POLAR_FACTOR: float = 0.1
SPREAD_FACTOR: float = 0.5
LABEL_SMOOTHING: float = 0.0

# == CONTRASTIVE (current settings) ==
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
EPOCHS: int = 150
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
