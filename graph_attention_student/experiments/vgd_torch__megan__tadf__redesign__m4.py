"""
TADF, phase 1: the redesigned loss at margin 4, without the subset fidelity term and with off-channel weight 1.
See vgd_torch__megan__tadf__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

DIFFERENCE_MARGIN_SCALE = 4.0

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__tadf__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
