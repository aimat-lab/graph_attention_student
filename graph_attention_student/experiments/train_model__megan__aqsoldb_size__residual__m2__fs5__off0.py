"""
AqSolDB size objectives, residual arm at margin scale 2 with FIDELITY_SUBSET_FACTOR = 5.0 and
OFF_CHANNEL_FACTOR = 0.0 (seed 42).

The colour of an atom follows the side of the average its molecule is on rather than what the atom does:
on the margin-2 models, switching a single red atom off in the red channel RAISES the prediction for a
third of the red atoms. The subset fidelity term applies the fidelity test to random parts of a channel, so
that an atom whose term acts against its channel is pushed out of it; the off-channel factor scales the
term that charges for mask in the channel opposite to the molecule's side, so that such an atom may be shown
in the other colour. Everything else is identical to train_model__megan__aqsoldb_size__residual__m2.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

FIDELITY_SUBSET_FACTOR = 5.0
OFF_CHANNEL_FACTOR = 0.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual__m2.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
