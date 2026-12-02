"""
QM9 polarizability, phase 1: residual target, margin 1, RDT_FACTOR = 0.3 instead of 1.0.

Every atom is marked in all six first arms although the margin 1 demand is only about half an atom (median) in
molecules of 8.8 atoms. The RDT term replaces everything outside the mask by random atoms and asks the prediction
to survive; for a nearly additive property every atom matters, so every atom stays in. This arm tests that.
See vgd_torch__megan__qm9__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_INDEX = 1
DIFFERENCE_MARGIN_SCALE = 1.0
RDT_FACTOR = 0.3
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__qm9__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
