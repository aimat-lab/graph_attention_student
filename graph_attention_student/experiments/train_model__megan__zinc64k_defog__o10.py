"""
zinc64k-defog sweep arm: IMPORTANCE_OFFSET = 1.0.

One of four arms run concurrently, one per GPU. Everything except the offset comes from
train_model__megan__zinc64k_defog.py; separate namespaces keep the arms from overwriting
each other's debug/ archive.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# :param IMPORTANCE_OFFSET: the swept knob; see the parent file.
IMPORTANCE_OFFSET: float = 1.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__zinc64k_defog.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
