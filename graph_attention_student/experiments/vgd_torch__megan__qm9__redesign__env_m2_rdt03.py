"""
QM9 polarizability, phase 1: residual to an atom-environment baseline, margin 2.0, RDT_FACTOR = 0.3.

The element-count baseline leaves a residual that is still about half to two thirds a sum over atom environments
(hybridisation, aromaticity, H count, small rings, neighbours; R2 0.53 and 0.67 for linear models), which is why every
atom stayed marked. Here the baseline is an MLP on those environment counts, cross-fitted on the training molecules
(qm9_offchannel/prepare_data.py --baseline environment; test R2 0.973 on alpha, residual std 1.3 Bohr^3 against 2.8),
so the residual holds the non-additive part. Subset fidelity 5, off-channel 0.5.
See vgd_torch__megan__qm9__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k_env'
TARGET_INDEX = 1
DIFFERENCE_MARGIN_SCALE = 2.0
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
