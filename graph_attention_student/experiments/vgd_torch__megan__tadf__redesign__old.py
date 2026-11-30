"""
TADF, phase 1: the loss as it was before the redesign (pooled explanation loss, no RDT), for reference.
See vgd_torch__megan__tadf__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

EXPLANATION_OBJECTIVE = 'pooled_bce'
RDT_FACTOR = 0.0
POLAR_FACTOR = 0.0
SPREAD_FACTOR = 0.0
REGRESSION_MARGIN = -0.1

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__tadf__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
