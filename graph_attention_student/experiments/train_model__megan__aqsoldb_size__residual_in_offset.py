"""
AqSolDB size objectives: the residual model with the size given to the network as a graph-level input
(graph_attr_mode 'offset').

Same target as train_model__megan__aqsoldb_size__residual (logS minus the size-only MLP), same split and
settings; in addition each graph carries two standardised inputs, the McGowan volume and the size MLP's
prediction, which are never explained or ablated. The question is whether the node channels still need to
encode the size compensation themselves: the residual model's non-polar carbons in large molecules are
marked red as often as blue, and a deletion test showed the model really uses them in the marked direction.

'concat' appends the two inputs to the input of the final dense layers, so the network can condition on
them. 'offset' adds a separate size-only network to the output. With the second, the size baseline could
be subtracted outside the channels, which lets them go back to explaining raw logS - the control that
shows whether the first one works for the right reason.
"""
from pycomex.functional.experiment import Experiment
from pycomex.utils import folder_path, file_namespace

TARGET_COLUMN_NAMES = ['residual']
TARGET_MODE = 'residual'
TARGET_NAMES = {0: 'logS residual to size model'}
CHANNEL_INFOS = {
    0: {'name': 'less soluble than size predicts', 'color': 'lightskyblue'},
    1: {'name': 'more soluble than size predicts', 'color': 'lightcoral'},
}
GRAPH_ATTR_COLUMNS = ['vx', 'size_mlp']
GRAPH_ATTR_DIM = 2
GRAPH_ATTR_MODE = 'offset'
__DEBUG__ = True
__TESTING__ = False

experiment = Experiment.extend(
    'train_model__megan__aqsoldb_size.py',
    base_path=folder_path(__file__),
    namespace=file_namespace(__file__),
    glob=globals(),
)
experiment.run_if_main()
