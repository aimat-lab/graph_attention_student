"""
AqSolDB size objectives, residual arm with DIFFERENCE_MARGIN_SCALE = 2.0 and RDT_FACTOR = 0.0 instead of
1.0 (seed 42).

Lowering the margin scale from 8 to 2 made the masks more selective, but below 2 nothing changes any more:
about 70 % of the atoms stay marked and the net pooled mass stays near 8 atoms per standard deviation of
the predicted deviation at scale 2, 1 and 0.5. The RDT term is the only other term that asks for atoms to
be included (everything outside the union of the masks is replaced by random atoms and the prediction has
to survive), and for a property that every atom contributes to, that asks for most of the molecule. This
arm tests whether the remaining breadth of the masks follows from that term. Everything else is identical
to train_model__megan__aqsoldb_size__residual__m2.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

RDT_FACTOR = 0.0
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size__residual__m2.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
