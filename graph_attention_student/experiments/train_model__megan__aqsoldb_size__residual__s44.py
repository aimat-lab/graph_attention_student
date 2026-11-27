"""
AqSolDB size objectives, residual arm, training seed 44 (seed 42 is train_model__megan__aqsoldb_size__residual).
Only the seed differs: the split, the size MLP and every other setting are shared, so the three seeds
measure how much the models and their explanations vary with weight initialisation and batch order.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

SEED = 44
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
