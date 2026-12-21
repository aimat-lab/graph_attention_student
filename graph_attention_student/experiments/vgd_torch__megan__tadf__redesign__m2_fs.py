"""
TADF, phase 1: margin 2 with subset fidelity at weight 5 and off-channel weight 0.5.
See vgd_torch__megan__tadf__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

DIFFERENCE_MARGIN_SCALE = 2.0
FIDELITY_SUBSET_FACTOR = 5.0
OFF_CHANNEL_FACTOR = 0.5

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__tadf__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
