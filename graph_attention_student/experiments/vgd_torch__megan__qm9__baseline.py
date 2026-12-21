"""
QM9 polarizability with the built-in global baseline: the network is trained on what an MLP on a few named global
properties of the molecule leaves over.

This reproduces the hand-made residual runs (vgd_torch__megan__qm9__redesign__hyb_*.py), where the residual labels were
written into a copy of the dataset beforehand, through the BASELINE parameter and the original dataset: the target
is the polarizability itself (TARGET_INDEX 0), and the baseline is fitted on the training molecules by the pipeline.
The baseline is an MLP with weight decay 1 on the element counts, the hydrogen count, the counts of sp, sp2 and sp3
atoms and the number of aromatic atoms. It explains about R2 0.94 of the polarizability on the test molecules and
leaves a residual that a model can learn from the structure (see the hybridisation baseline of the earlier runs).
Everything else is as in vgd_torch__megan__qm9__redesign.py with margin 1, subset fidelity 5 and off-channel 0.5.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k'
TARGET_INDEX = 0
DIFFERENCE_MARGIN_SCALE = 1.0
RDT_FACTOR = 1.0
BASELINE = {
    'properties': ['count_C', 'count_N', 'count_O', 'count_F', 'num_hydrogens',
                   'count_sp', 'count_sp2', 'count_sp3', 'num_aromatic_atoms'],
    'regressor': 'sklearn.neural_network.MLPRegressor',
    'regressor_kwargs': {'hidden_layer_sizes': [64, 64], 'alpha': 1.0, 'max_iter': 3000, 'early_stopping': True,
                         'validation_fraction': 0.1, 'n_iter_no_change': 50, 'random_state': 42},
}
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__qm9__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
