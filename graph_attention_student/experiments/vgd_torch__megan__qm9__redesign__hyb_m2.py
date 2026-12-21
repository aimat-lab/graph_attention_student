"""
QM9 polarizability, phase 1: residual to a hybridisation-level baseline, margin 2.0, RDT_FACTOR = 1.0.

The element-count baseline left a residual that is still largely a sum over atom environments (every atom stayed marked);
a baseline on the full environments (hydrogens, rings, neighbours) leaves almost nothing learnable (a model on Morgan counts
reaches R2 0.0 to 0.36 on its residual). This baseline is in between: an MLP (weight decay 1) on the counts of
(element, hybridisation, aromatic) per heavy atom plus the total H count (qm9_offchannel/prepare_data.py --baseline hybridisation;
test R2 0.944 on alpha, residual std 1.9 Bohr^3 against 2.8), and its residual is learnable from structure (ridge 0.52, trees 0.65 on Morgan counts).
Subset fidelity 5, off-channel 0.5. See vgd_torch__megan__qm9__redesign.py.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/qm9_sub25k_hyb'
TARGET_INDEX = 1
DIFFERENCE_MARGIN_SCALE = 2.0
RDT_FACTOR = 1.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__qm9__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
