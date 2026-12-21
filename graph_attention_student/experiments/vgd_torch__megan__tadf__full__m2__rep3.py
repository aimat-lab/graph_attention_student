"""
TADF, phase 2: margin 2 on the full dataset (about 460,000 molecules), without the subset fidelity term.

Chosen after phase 1 (vgd_torch__megan__tadf__redesign*.py, 100,000-molecule subsample): margin scale 2, RDT 1.0.
The subset fidelity term is left out at the user's request; the off-channel weight is 1 (assumed: in phase 1 the
weight 0.5 was part of the subset fidelity arms). The test set is the 5,000 molecules of phase 1 (their global
element indices), so the results are comparable; validation molecules are drawn from the rest. 25 epochs, as in
the earlier full-set run of vgd_torch__megan__tadf.py. The dataset is read from the copy on /media/ssd2 so that
desa can reach it.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/tadf'
DIFFERENCE_MARGIN_SCALE = 2.0
FIDELITY_SUBSET_FACTOR = 0.0
OFF_CHANNEL_FACTOR = 1.0
EPOCHS = 25
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__tadf__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
