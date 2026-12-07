"""
QM9 polarizability with the built-in global baseline, margin 1.0, RDT_FACTOR = 1.0 (smoke test of the pipeline: 2 epochs).
See vgd_torch__megan__qm9__baseline.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

DIFFERENCE_MARGIN_SCALE = 1.0
RDT_FACTOR = 1.0
__DEBUG__ = True
__TESTING__ = True

experiment = Experiment.extend(
    'vgd_torch__megan__qm9__baseline.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
