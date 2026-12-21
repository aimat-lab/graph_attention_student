"""
Solubility variant of the design-B pilot: the three arms of pilot_megan_select_predict__logp.py
on the ``aqsoldb`` visual graph dataset. It holds the same molecules as ``logp``, labelled with
their measured aqueous solubility (logS) instead of the computed ClogP.

logS has no per-atom ground truth. Its largest part is lipophilicity - the general solubility
equation reads logS = 0.5 - logP - 0.01 (MP - 25), and ClogP alone explains 59% of the variance
here (Pearson -0.77) - so the negated Crippen contributions serve as a proxy: atoms that raise
logP should lower the solubility (channel 0) and polar atoms should raise it (channel 1). The
melting point term (crystal packing, symmetry, hydrogen-bond networks) is a property of the whole
molecule with no per-atom form, so even a perfect model agrees with the proxy only in part. The
'explanation', 'attribution' and 'mixed' blocks of metrics.json are against this proxy.

    python pilot_megan_select_predict__aqsoldb.py --__DEBUG__=False --__PREFIX__='"megan"' --MODEL_TYPE='"megan"'
    python pilot_megan_select_predict__aqsoldb.py --__DEBUG__=False --__PREFIX__='"sp_gated"' --MODEL_TYPE='"select_predict"'
    python pilot_megan_select_predict__aqsoldb.py --__DEBUG__=False --__PREFIX__='"sp_ungated"' --MODEL_TYPE='"select_predict"' --PREDICTOR_GATING=False
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

# :param VISUAL_GRAPH_DATASET:
#       Folder of the visual graph dataset. Only the json files are read.
VISUAL_GRAPH_DATASET: str = '/media/ssd/.visual_graph_datasets/datasets/aqsoldb'
# :param CONTRIB_SIGN:
#       The negated Crippen contributions are the proxy reference for the solubility.
CONTRIB_SIGN: float = -1.0
# :param EXACT_TRUTH:
#       The label is not the sum of the contributions, so no molecule is checked against it.
EXACT_TRUTH: bool = False

__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'pilot_megan_select_predict__logp.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)

experiment.run_if_main()
