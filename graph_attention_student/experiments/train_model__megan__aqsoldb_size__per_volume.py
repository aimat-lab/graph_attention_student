"""
AqSolDB size objectives, arm 2 of 3: logS per unit of molecular volume.

The target is logS / V with V the McGowan characteristic volume in units of 100 cm^3/mol, so the model
predicts how soluble a molecule is per unit of volume and the explanation channels split at the mean of
THAT quantity. logs_scale_metrics.json multiplies the prediction by V to report errors on the logS
scale. The target has a heavy tail (small inorganics such as BeO, V = 0.26, reach -27.8); the shared
knobs are used unchanged. Everything else comes from train_model__megan__aqsoldb_size.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_COLUMN_NAMES = ['logs_per_vx']
TARGET_MODE = 'per_volume'
TARGET_NAMES = {0: 'logS per volume'}
CHANNEL_INFOS = {
    0: {'name': 'decreases solubility per volume', 'color': 'lightskyblue'},
    1: {'name': 'increases solubility per volume', 'color': 'lightcoral'},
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
