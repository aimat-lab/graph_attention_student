"""
AqSolDB size objectives, residual arm with DIFFERENCE_MARGIN_SCALE = 2.0, training seed 44 (seed 42 is
train_model__megan__aqsoldb_size__residual__m2). Only the seed differs, to tell the effect of the lower
margin scale from the variation between seeds.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

SEED = 44
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual__m2.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
