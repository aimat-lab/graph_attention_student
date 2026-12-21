"""
AqSolDB size objectives, arm 1 of 3: the normal objective. MEGAN predicts logS directly, with the
margin loss, the RDT loss and the rest of the modern pipeline. Everything comes from
train_model__megan__aqsoldb_size.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_COLUMN_NAMES = ['logs']
TARGET_MODE = 'logs'
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
