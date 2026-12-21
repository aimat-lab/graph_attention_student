"""
AqSolDB size objectives, residual arm at margin scale 2 with FIDELITY_SUBSET_FACTOR = 5.0 and
OFF_CHANNEL_FACTOR = 0.3, training seed 43 (seed 42 is
train_model__megan__aqsoldb_size__residual__m2__fs5__off03). Only the seed differs.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

SEED = 43
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual__m2__fs5__off03.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
