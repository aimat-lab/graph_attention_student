"""
Mutagenicity, redesign recipe with FIDELITY_SUBSET_FACTOR = 5.0 and OFF_CHANNEL_FACTOR = 0.5.
Subset fidelity with off-channel weight 0.5, training 2 of 3.

Part of the test whether the two settings that improved the explanations on AqSolDB and on rb_dual_motifs_v2
(the fidelity test on random parts of a channel, and a lower charge on mask in the channel of the class the
molecule does not belong to) carry over to a classification task. Everything else is the redesign recipe
unchanged (margin 4, RDT 1.0, polarization 0.1, 100 epochs). SEED is 42 in every arm, which in this pipeline
fixes the test and validation split only - the training itself is not seeded - so all arms are scored on the
same 650 test molecules and a repeat is an independent training. The dataset is read from a copy on
/media/ssd2 so that both cluster nodes can reach it. Evaluation: experiments/mutagenicity_offchannel.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/mutag'
FIDELITY_SUBSET_FACTOR = 5.0
FIDELITY_SUBSET_FRACTION = 0.15
OFF_CHANNEL_FACTOR = 0.5
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__mutagenicity__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
