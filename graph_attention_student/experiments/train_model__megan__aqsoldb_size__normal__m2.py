"""
AqSolDB size objectives, normal arm (logS as the target) with DIFFERENCE_MARGIN_SCALE = 2.0 instead of
8.0 (seed 42).

On the residual target, lowering the margin scale from 8 to 2 made the masks more selective inside a
molecule at unchanged accuracy (three seeds). This arm asks the same of the normal model, to complete the
comparison of the two targets at both margin scales: does the lower margin alone remove the size
dependence of the explanations, or is the residual target still needed for that? Everything else is
identical to train_model__megan__aqsoldb_size__normal.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

DIFFERENCE_MARGIN_SCALE = 2.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__normal.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
