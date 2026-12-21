"""
AqSolDB size objectives, residual arm with DIFFERENCE_MARGIN_SCALE = 1.0 instead of 8.0 (seed 42).

The difference-margin objective asks the on-channel's pooled importance to exceed the off-channel's by
scale * |y - mean| / std, counted in atoms. At scale 8.0 that demand is a median of 4.5 atoms and 12 atoms
at the 90th percentile on the residual target, more than the number of heteroatoms in 54 % of the
molecules, and the net pooled mass of the trained models follows it (Pearson 0.84, slope 1.3). This arm
tests whether the broad single-coloured masks (red on non-polar carbons of large molecules that are
predicted to be more soluble than their size suggests) follow from that demand. Everything else is
identical to train_model__megan__aqsoldb_size__residual.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

DIFFERENCE_MARGIN_SCALE = 1.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
