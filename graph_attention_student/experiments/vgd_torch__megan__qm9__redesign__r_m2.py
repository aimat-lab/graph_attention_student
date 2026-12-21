"""
QM9 polarizability, phase 1: alpha minus the composition baseline as the target, margin 2, subset fidelity 5, off-channel 0.5.
See vgd_torch__megan__qm9__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_INDEX = 1
DIFFERENCE_MARGIN_SCALE = 2.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__qm9__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
