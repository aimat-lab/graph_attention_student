"""
Mutagenicity, smaller masks: DIFFERENCE_MARGIN_SCALE = 1.0, RDT_FACTOR = 1.0,
DIFFERENCE_MARGIN_CLASS_WEIGHTS = [0.0, 1.0].
Margin 1 for the mutagenic class only; no margin demand for the non-mutagenic class. Training 3 of 3.

On this dataset the masks cover more than half of the molecule (about 10 atoms marked mutagenic in a molecule
predicted mutagenic, 7 to 10 marked non-mutagenic in one predicted non-mutagenic), and most marked atoms do not
change the prediction when switched off. The margin term asks the channel of the true class to lead by
DIFFERENCE_MARGIN_SCALE / IMPORTANCE_OFFSET fully marked atoms in every molecule - 8 atoms at the recipe's
margin of 4 - also for the non-mutagenic class, which is the absence of an alert and has nothing to point at.
These arms lower that demand, or remove it for the non-mutagenic class only (class weights [0, 1]). All use
the subset fidelity term in its class-probability form at weight 20 and the off-channel weight 1; everything
else is the redesign recipe, same split in every arm. Evaluation: experiments/mutagenicity_offchannel.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/mutag'
FIDELITY_SUBSET_FACTOR = 20.0
FIDELITY_SUBSET_FRACTION = 0.15
OFF_CHANNEL_FACTOR = 1.0
DIFFERENCE_MARGIN_SCALE = 1.0
DIFFERENCE_MARGIN_CLASS_WEIGHTS = [0.0, 1.0]
RDT_FACTOR = 1.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__mutagenicity__redesign.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
