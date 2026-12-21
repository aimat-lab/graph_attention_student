"""
MEGAN on the TADF dataset (singlet-triplet gap dEST in eV) with the redesigned explanation loss, phase 1.

The dataset (Gomez-Bombarelli et al., Nature Materials 2016) holds about 460,000 donor-linker-acceptor molecules
built combinatorially from 110 donor and 105 acceptor fragments, with TD-DFT values. The element target vector
is [dEST, oscillator strength, TADF rate]; vgd_torch__megan__tadf.py trains on the first entry.

Expected: only certain groups set the gap, so the masks should be compact. What was found before training:
- size explains little of dEST (R2 0.02 from the heavy-atom count, 0.21 from five size descriptors), so no
  size baseline or residual target is used;
- group presence explains R2 0.41 additively and donor x acceptor products add nothing;
- donors lower the gap most (molecules with a diarylamine nitrogen 0.20 eV against 0.70 without); a donor
  nitrogen on an ortho-substituted ring (a proxy for a twisted donor-acceptor bond) lowers it further among
  donor-acceptor molecules (0.13 against 0.21 eV);
- molecules without a donor have high gaps (0.83 eV on average) - nothing lowers it, so the channel for
  'raises the gap' has nothing specific to point at there.
Agreed with the user: target dEST, colours relative to the mean (the default split), the molecules without a
donor left to the margin calibration, chemical correctness judged against literature rules.

Phase 1 runs on a fixed random subsample of 100,000 molecules (tadf_offchannel/make_subset.py) with a fixed
test set of 5,000 of them that phase 2 reuses on the full set. The arms differ only in the explanation loss:
the redesign (difference margin, RDT on the raw mask, polarization, spread) at several margin scales, with and
without the subset fidelity term and a lowered off-channel weight. Architecture and optimiser are those of
vgd_torch__megan__tadf.py.
"""
import pathlib

from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

PATH = pathlib.Path(__file__).parent.absolute()

VISUAL_GRAPH_DATASET: str = '/media/ssd2/.visual_graph_datasets/datasets/tadf_sub100k'
TEST_INDICES_PATH: str = str(PATH / 'tadf_offchannel' / 'test_indices.json')
NUM_VAL: int = 5000
NUM_EXAMPLES: int = 25

# == EXPLANATION OBJECTIVE ==
EXPLANATION_OBJECTIVE: str = 'difference_margin'
# :param DIFFERENCE_MARGIN_SCALE: does not transfer between datasets; set per arm.
DIFFERENCE_MARGIN_SCALE: float = 4.0
# :param REGRESSION_MARGIN: must be positive for the margin block to run.
REGRESSION_MARGIN: float = 0.1
RDT_FACTOR: float = 1.0
RDT_MASK_ONLY: bool = True
RDT_USE_RAW: bool = True
RDT_WARMUP: float = 0.0
RDT_RAMP: float = 0.0
RDT_SAMPLES: int = 1
POLAR_FACTOR: float = 0.3
SPREAD_FACTOR: float = 0.5
SPARSITY_FACTOR: float = 1.0
FIDELITY_SUBSET_FACTOR: float = 0.0
FIDELITY_SUBSET_FRACTION: float = 0.15
OFF_CHANNEL_FACTOR: float = 1.0

EPOCHS: int = 40

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'vgd_torch__megan__tadf.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
