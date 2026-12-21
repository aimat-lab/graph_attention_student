"""
TADF, phase 2: margin 2 with subset fidelity on the full dataset (about 460,000 molecules), training 1 of 2.

The phase 1 setting that was chosen (vgd_torch__megan__tadf__redesign__m2_fs.py): margin scale 2, RDT 1.0, subset
fidelity at weight 5, off-channel weight 0.5. The three trainings without subset fidelity are
vgd_torch__megan__tadf__full__m2*.py. Same 5,000 test molecules as phase 1, 25 epochs, dataset read from the copy
on /media/ssd2. The training is not seeded, so the two trainings are independent.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

VISUAL_GRAPH_DATASET = '/media/ssd2/.visual_graph_datasets/datasets/tadf'
DIFFERENCE_MARGIN_SCALE = 2.0
FIDELITY_SUBSET_FACTOR = 5.0
OFF_CHANNEL_FACTOR = 0.5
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
