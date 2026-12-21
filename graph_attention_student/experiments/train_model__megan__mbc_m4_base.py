"""
MBC m=4, 100k -- BASELINE arm under MEGAN 1.6.0.

Every new 1.6.0 explanation term is left OFF, so the objective is exactly 1.5.0's
`pooled_bce`.  What this arm does NOT reproduce is 1.5.0's concept extraction, because
`leave_one_out_fix` defaults to True and changes `leave_one_out_deviations` -- which is
precisely the quantity `megan_global_explanations.extract_concepts` clusters.  That is why
this arm exists at all: without it, any difference in the redesign arm is confounded
between the new losses and the new normalizer.

Everything else is the config that reaches R2 0.9735 on data/e08 and R2 0.950 on the m=4
gate pool, unchanged.
"""
import os

from pycomex.functional.experiment import Experiment
from pycomex.utils import file_namespace, folder_path

CIRCUIT_XAI_PATH = '/media/ssd2/Programming/defog-megan/scripts/circuit_xai'

CSV_FILE_PATH: str = os.path.join(CIRCUIT_XAI_PATH, 'data', 'mbc_m4', 'circuits_gauss.csv')
PROCESSING_PATH: str = os.path.join(CIRCUIT_XAI_PATH,
                                    'circuit_processing_mbc_linegraph.py')
TARGET_NAMES: dict = {0: 'mirror-band contrast (rank-gaussianised)'}
CHANNEL_INFOS: dict = {
    0: {'name': 'tilts toward the high band', 'color': 'skyblue'},
    1: {'name': 'tilts toward the low band', 'color': 'coral'},
}

# :param USE_BOOTSTRAPPING:
#       MUST stay False.  The inherited default is True and holds out ~37% of the training
#       data every run; that was the actual cause of the "R2 ceiling" that cost a
#       multi-agent investigation on the previous pool.
# :param NUM_TEST / NUM_VAL:
#       FIXED COUNTS, not fractions.  The inherited 0.1 gives a 10_000-graph test split on
#       a 100k pool, and every post-training step scales with it -- explanation fidelity,
#       leave-one-out, the example PDFs.  2_000 is already far more than any of those
#       numbers need, and it hands 96_000 graphs to training instead of 81_000.
NUM_TEST: int = 2_000
NUM_VAL: int = 2_000
# :param DO_CLUSTERING:
#       Off, explicitly rather than by inheritance.  Concept extraction runs separately
#       against the saved checkpoint (extract_circuit_concepts.py); doing it inline costs
#       time and buys nothing.
DO_CLUSTERING: bool = False

USE_BOOTSTRAPPING: bool = False
# :param LR_SCHEDULER:
#       None, not 'cyclic'.  A cyclic schedule ends a short run mid-cycle at a high
#       learning rate, leaving the model measurably worse than where it passed.
LR_SCHEDULER = None
EPOCHS: int = 30

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__circuits.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)

experiment.run_if_main()
