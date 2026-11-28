"""
rb_dual_motifs_v2, redesign recipe with FIDELITY_SUBSET_FACTOR = 0.0 and OFF_CHANNEL_FACTOR = 1.0.
Arm A, repeat: the unchanged recipe trained a second time, to measure how much two trainings differ.

Part of the test whether the two settings that improved the explanations on AqSolDB (the fidelity test on
random parts of a channel, and a lower charge on the colour opposite to the side of the mean a graph is on)
carry over to this benchmark, where the true sign of every motif node is known (node_importances_2).
Everything else is the redesign recipe unchanged (margin scale 4, RDT 1.0, 40 epochs); the margin scale is
calibrated per dataset and is deliberately not taken from AqSolDB. SEED is 42 in every arm, which in this
pipeline fixes the test and validation split only - the training itself is not seeded - so all arms are
scored on the same test graphs. The dataset is read from a copy on /media/ssd2 so that both cluster nodes
can reach it. Evaluation: experiments/rb_dual_offchannel.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/rb_dual_motifs_v2'
FIDELITY_SUBSET_FACTOR = 0.0
FIDELITY_SUBSET_FRACTION = 0.15
OFF_CHANNEL_FACTOR = 1.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__rb_dual_motifs_v2__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
