"""
MBC m=4, 100k -- REDESIGN arm: the 1.6.0 explanation objective in full.

Paired with train_model__megan__mbc_m4_base.py, which is identical except that every term
below is off.  The difference between the two arms is attributable to the redesign.

WHY THIS IS THE RIGHT EXPERIMENT FOR THIS DATASET.  The gate run on the m=4 pool passed
three of four criteria -- mask saturation fell 0.97 -> 0.370 and concept sign agreement rose
to a median of 0.943 -- but concept extraction still produced two blobs holding 91% of
memberships, and they were NOT explained by attribution being spread out.  1.6.0's stated
motivation is the same defect from the model side: a pooled sum over node importances "says
how much to highlight and never where", so a motif can be justified by any sufficient
subset of its nodes and sparsity prunes the rest.

Values are the shipped regression reference (vgd_torch__megan__rb_dual_motifs_v2__redesign)
taken UNCHANGED, deliberately.

  DIFFERENCE_MARGIN_SCALE is the one parameter the changelog says does not transfer between
  datasets -- the same nominal value was satisfied by 6% of graphs on one and 83% on
  another.  It is left at the reference 4.0 and the `margin_met` metric is read rather than
  assumed.  If it turns out non-binding on MBC, that is a reportable result about this
  dataset, not a reason to have quietly tuned it first.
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

# == THE 1.6.0 EXPLANATION OBJECTIVE ==

# :param EXPLANATION_OBJECTIVE:
#       Ask the on-channel pooled importance to EXCEED the off-channel by a margin, rather
#       than to reach a fixed setpoint.  A sum is invariant to spreading the same mass over
#       more nodes, so the old objective said how much to highlight and never where.
EXPLANATION_OBJECTIVE: str = 'difference_margin'
# :param DIFFERENCE_MARGIN_SCALE:
#       Reference value, NOT calibrated for MBC -- see the module docstring.  Read
#       `margin_met` in the metrics grid before believing this binds.
DIFFERENCE_MARGIN_SCALE: float = 4.0
REGRESSION_MARGIN: float = 0.1

# :param RDT_FACTOR:
#       Randomise everything outside the mask and require the prediction to survive.  This
#       is what makes a node's membership NECESSARY rather than merely consistent, and it
#       is the term that defends the nodes the margin no longer needs.
RDT_FACTOR: float = 1.0
# :param RDT_MASK_ONLY:
#       Freeze the weights for the RDT pass so its gradient reaches only the mask.  Without
#       it the cheaper way to satisfy the term is to make the network noise-robust instead
#       of fixing the mask.
RDT_MASK_ONLY: bool = True
# :param RDT_USE_RAW:
#       Blend on the raw importance, not the normalised mask -- otherwise the model can
#       protect more nodes by lowering the per-graph maximum rather than raising the others.
RDT_USE_RAW: bool = True
# :param RDT_WARMUP / RDT_RAMP:
#       Both zero: active from the first step.  Ramping it in let the relevant nodes die
#       before the term could defend them, which was the original failure.
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
RDT_SAMPLES: int = 1

# :param POLAR_FACTOR: drive mask values toward 0 or 1 through x(1-x).
POLAR_FACTOR: float = 0.3
# :param SPREAD_FACTOR: penalise effective support size L1^2/L2^2 per graph and channel.
SPREAD_FACTOR: float = 0.5
SPARSITY_FACTOR: float = 1.0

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
