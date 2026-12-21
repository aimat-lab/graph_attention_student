"""
AqSolDB size objectives, residual model with the size as a concatenated graph-level input, training seed 44
(seed 42 is train_model__megan__aqsoldb_size__residual_in_concat). Only the seed differs.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

SEED = 44
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual_in_concat.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
