"""
AqSolDB size objectives, arm 3 of 3: MEGAN predicts only what size does not explain.

A size-only MLP (McGowan volume as its single input, fit on the training molecules only, see
aqsoldb_size/prepare_data.py) predicts logS; the target here is logS minus that prediction. The
explanation channels split at the mean residual: positive = more soluble than the molecule's size
predicts, negative = less soluble. The final logS prediction is MLP(V) + MEGAN, which is what
logs_scale_metrics.json reports. Everything else comes from train_model__megan__aqsoldb_size.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_COLUMN_NAMES = ['residual']
TARGET_MODE = 'residual'
TARGET_NAMES = {0: 'logS residual to size model'}
CHANNEL_INFOS = {
    0: {'name': 'less soluble than size predicts', 'color': 'lightskyblue'},
    1: {'name': 'more soluble than size predicts', 'color': 'lightcoral'},
}
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
