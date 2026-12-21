import os
import copy
import typing as t
from typing import List, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
import visual_graph_datasets.typing as tv
from rich.pretty import pprint
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from torch_geometric.nn.aggr import SumAggregation
from torch_geometric.nn.aggr import MeanAggregation
from torch_geometric.data import Data
from torch_geometric.utils import scatter


from graph_attention_student.utils import get_version
from graph_attention_student.torch.utils import torch_gauss
from graph_attention_student.torch.utils import EvidentialLoss
from graph_attention_student.torch.utils import hoyer_square_reg
from graph_attention_student.torch.model import AbstractGraphModel
from graph_attention_student.torch.model import UncertaintyEstimatorMixin
from graph_attention_student.torch.baseline import BaselineError
from graph_attention_student.torch.baseline import GlobalBaseline
from graph_attention_student.torch.layers import ParallelHeadAttention
from graph_attention_student.torch.layers import GraphAttentionLayer
from graph_attention_student.torch.layers import GraphAttentionLayerV2
from graph_attention_student.torch.layers import GraphAttentionLayerV3
from graph_attention_student.torch.layers import MaskExpansionLayer



class MveMixin:
    """
    
    This Mixin expects the following conditions to be implemented:
    - The base class has to be a subclass of ``pl.LightningModule``
    - The base class has to have an attribute ``self.embedding_dim`` which defines the dimensionality of 
      the graph embedding vector that is pooled after the graph encoder part of the network.
    """
    def __init__(self,
                 variance_units: List[int] = [32, 16, 1],
                 nll_beta: float = 0.5,
                 mve_active: bool = False,
                 ):
        
        self.nll_beta = nll_beta
        self.variance_units = variance_units
        self.mve_active = mve_active
        
        self.hparams.update({
            'variance_units': variance_units,
            'nll_beta': nll_beta,
            'mve_active': mve_active,
        })
        
        self.variance_layers = nn.ModuleList()
        prev_features = self.embedding_dim * self.num_channels
        for i, num_features in enumerate(variance_units, start=1):
            
            # For the intermediate layers we apply batch norm and a non-linear activation function
            if i != len(variance_units):
                lay = nn.Sequential(
                    nn.Linear(in_features=prev_features, out_features=num_features),
                    nn.BatchNorm1d(num_features),
                    nn.SiLU(),
                )
            
            # For the last layer we dont want to apply the non-linear activation but instead use a softplus 
            # activation function to ensure that the predicted variance is always positive.
            if i == len(variance_units):
                lay = nn.Sequential(
                    nn.Linear(in_features=prev_features, out_features=num_features),
                    nn.Softplus(),
                )
            
            prev_features = num_features
            self.variance_layers.append(lay)
        
    def after_forward(self,
                data: Data,
                info: dict,
                *args, **kwargs
                ) -> Dict[str, torch.Tensor]:
        
        graph_embedding = info['graph_embedding'].reshape(info['graph_embedding'].shape[0], -1)
        #print('graph embedding shape', graph_embedding.shape)
        graph_variance = graph_embedding
        for lay in self.variance_layers:
            graph_variance = lay(graph_variance)
            
        info['graph_variance'] = graph_variance
        
        return info

    def activate_mve_training(self):
        
        # Here we are going to dynamically replace the ``training_prediction`` method of the model with the local 
        # implementation that implements the MVE NLL loss. This method is called within the primary ``train_step`` 
        # method to calculate the prediction loss. By switching these we can easily switch between the normal
        # prediction loss and the MVE loss
        setattr(self, 'training_prediction_', self.training_prediction)
        setattr(self, 'training_prediction', self.training_prediction_mve)
        self.mve_active = True

    def deactivate_mve_training(self):
        
        if not hasattr(self, 'training_prediction_'):
            raise ValueError('MVE training is not active!')
        
        setattr(self, 'training_prediction', self.training_prediction_)
        self.mve_actvie = False

    def training_prediction_mve(self,
                                data: Data,
                                info: dict,
                                batch_size: int,
                                *args, **kwargs
                                ) -> torch.Tensor:
        
        # out_pred: (B, O)
        out_pred = info['graph_output']
        # out_pred: (B, O)
        out_true = self._targets(data)
        # out_var: (B, O)
        out_var = info['graph_variance']
        
        out_std = torch.sqrt(out_var)
        
        nll_loss = 0.5 * out_std.detach() ** (2 * self.nll_beta) * ( (out_pred - out_true).pow(2) / out_var + torch.log(out_var) )
        nll_loss = nll_loss.mean()
        self.log('loss_mve', nll_loss, on_epoch=True, on_step=False)

        return nll_loss
    
    
class MveCallback(pl.Callback):
    
    def __init__(self,
                 warmup_epochs: int = 100,
                 ):
        self.warmup_epochs = warmup_epochs
        self.is_active = False
        
    def on_train_start(self, trainer, pl_module):
        print('MVE callback registered...')
        
    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch >= self.warmup_epochs and not self.is_active:
            print('activating MVE training...')
            pl_module.activate_mve_training()
            self.is_active = True


class Megan(MveMixin, AbstractGraphModel):
    """
    **SHAPE DOCUMENTATION**
    
    In the context of this class, the following abbreviations are used:
    
    - B: The number of graphs in one batche
    - V: The number of nodes in a graph
    - E: The number of edges in a graph
    - N_l: The dimensionality of the node feature vector after layer l
    - D: The dimensionality of the graph embedding of a single channel
    - M: The dimensionality of the edge feature vector
    - K: The number of importance channels
    
    :param node_dim: the integer number of features of the input node features vectors
    :param edge_dim: the integer number of features of the input edge feature vectors
    :param units: A list of integers, where each entry defines one layer in the attention-based graph
        encoder part of the network. The integer number defines the number of hidden units.
    :param importance_mode: A string identifier which defines what kind of task to be solved w.r.t 
        the model's explanation masks.
    :param importance_factor: A float factor that is multiplied with the explanation co-training loss
    :param num_channels: The integer number of explanation channels. For a regression task this has 
        to be ==2, for a classification task this has to equal to the number of possible classes.
    :param importance_units: A list of integers, where each entry defines one layer in the dense network 
        that predicts the node attention mask from the node embedding vector. The integer number 
        defines the number of hidden units.
    :param importance_offset: A float integer that influences the behavior of the explanation co-training
        procedure. In an approximative sense, this parameter influences how much of the graph will be 
        covered by the explanations. Lower values tend to produce more focused explanations, while higher 
        values may result in more expansive explanations.
    :param projection_units: A list of integers, where each entry defines one layer in the dense 
        networks that project the graph embedding into the graph projection. The integer number 
        defines the number of hidden units. The last integer in this list will determine the 
        dimensionality of the graph embeddings for each channel. Every explanation channel, will 
        have it's own projection network.
    :param sparsity_factor: A float factor that is multiplied with the sparsity regularization loss.
        The higher this factor the more the explanations will be promoted to be sparse (less nodes 
        being highlighted as important)
    :param final_units: A list of integers, where each entry defines one layer in the final prediction 
        MLP of the network. Each integer entry defines the hidden layers size of the corresponding layer.
        The last value in this list determines the output shape of the entire network and therefore has 
        to match the number of target values in the dataset.
    :param prediction_mode: A string identifier that determines what kind of task the network should 
        be used for - regression or classification. This determines the loss function that will be used 
        for the training of the prediction output.
    :param use_bias: A boolean flag of whether to use bias terms in the networks.
    :param learning_rate: A float value which determines the learning rate during the gradient descent 
        optimization of the network.
    """
    
    # :attr IMPORTANCE_MODES:
    #       This attribute defines the possible values for the "importance_mode" parameter of the model
    #       that parameter determines how the explanation co-training procedure is realized during the 
    #       models training_step.
    #       For None, the explanation co-training is disabled completely.
    IMPORTANCE_MODES = [None, 'regression', 'classification']
    # :attr PREDICTION_MODES:
    #       This attribute defines the possible values for the "prediction_mode" parameter of the model
    #       that determines whether the model is supposed to solve a regression or a classification task
    PREDICTION_MODES = ['regression', 'classification', 'bce']
    
    def __init__(self,
                 # encoder-related
                 node_dim: int = 3,
                 edge_dim: int = 1,
                 units: t.List[int] = [64, 64, 64],
                 hidden_units: int = 128,
                 encoder_dropout_rate: float = 0.0,
                 layer_version: t.Literal['v1', 'v2'] = 'v2',
                 # explanation-related
                 importance_units: t.List[int] = [ ],
                 projection_units: t.List[int] = [64, ],
                 num_channels: int = 2,
                 importance_mode: t.Optional[str] = None,
                 importance_factor: float = 0.0,
                 importance_offset: float = 0.1,
                 importance_target: t.Literal['node', 'edge'] = 'node',
                 regression_reference: float = 0.0,
                 regression_margin: float = 0.0,
                 regression_split: t.Optional[float] = None,
                 graph_attr_dim: int = 0,
                 graph_attr_mode: t.Literal['concat', 'offset'] = 'concat',
                 sparsity_factor: float = 0.0,
                 # ~ explanation loss redesign
                 # These defaults reproduce the original behaviour, so an experiment that does not
                 # set them trains exactly as it did before. See the attribute docstrings below.
                 explanation_objective: t.Literal['pooled_bce', 'difference_margin'] = 'pooled_bce',
                 difference_margin_scale: float = 1.0,
                 difference_margin_class_weights: t.Optional[t.List[float]] = None,
                 spread_factor: float = 0.0,
                 polar_factor: float = 0.0,
                 rdt_factor: float = 0.0,
                 rdt_samples: int = 1,
                 rdt_mask_only: bool = True,
                 rdt_use_raw: bool = False,
                 rdt_warmup: float = 0.0,
                 rdt_ramp: float = 0.3,
                 fidelity_subset_factor: float = 0.0,
                 fidelity_subset_fraction: float = 0.15,
                 off_channel_factor: float = 1.0,
                 leave_one_out_fix: bool = True,
                 attention_aggregation: t.Literal['sum', 'min', 'max'] = 'max',
                 normalize_embedding: bool = False,
                 fidelity_factor: float = 0.0,
                 # contrastive representation related
                 contrastive_factor: float = 0.0,
                 contrastive_noise: float = 0.1,
                 contrastive_temp: float = 1.0,
                 contrastive_beta: float = 1.0,
                 contrastive_tau: float = 0.1,
                 contrastive_units: int = 1028,
                 contrastive_queue_size: int = 4096,
                 contrastive_momentum: float = 0.999,
                 contrastive_detach_importance: bool = True,
                 # uniformity regularization on graph embeddings
                 uniformity_factor: float = 0.0,
                 uniformity_t: float = 2.0,
                 # prediction-related
                 final_units: t.List[int] = [16, 1],
                 final_dropout_rate: float = 0.0,
                 prediction_mode: t.Literal['regression', 'classification', 'bce'] = 'regression',
                 prediction_factor: float = 1.0,
                 use_bias: bool = True,
                 # classification only
                 class_weights: t.Optional[list] = None,
                 output_norm: t.Optional[float] = None,
                 label_smoothing: float = 0.0,
                 # training-related
                 learning_rate: float = 1e-3,
                 lr_scheduler: Optional[str] = None,
                 bn_momentum: float = 0.1,
                 # global baseline
                 baseline: t.Optional[GlobalBaseline] = None,
                 ):
        pl.LightningModule.__init__(self)

        # Container for batch-level metrics, read by training metrics callbacks.
        # Populated at the end of each training_step, overwritten each batch.
        self.batch_metrics: Dict[str, torch.Tensor] = {}
        # Set by the difference-margin objective each step and forwarded through
        # batch_metrics, so the training grid can plot whether the margin is binding.
        self._last_margin_met: t.Optional[torch.Tensor] = None

        # The last integer value in the list of final_units determines the output dimension of the network aka how
        # many graph properties the network will predict at the same time.
        self.out_dim = final_units[-1]

        # :attr baseline:
        #       An optional fitted ``GlobalBaseline``: the part of the target that is predicted from named
        #       global properties of the graph. If it is given, the model is trained on the residual
        #       ``y - baseline`` only, and the explanation channels refer to that residual (channel 0: below
        #       what the global properties predict, channel 1: above). ``forward`` then additionally returns
        #       ``graph_baseline`` and ``graph_total``, and ``forward_graphs`` and ``predict_graphs`` return
        #       the total ``baseline + residual`` as ``graph_output``. The data has to carry the baseline
        #       prediction as ``Data.baseline`` (see ``data_list_from_graphs(graphs, baseline=...)``).
        self.baseline: t.Optional[GlobalBaseline] = None
        if baseline is not None:
            self.baseline = self._checked_baseline(baseline, prediction_mode, self.out_dim)
        self.importance_factor = importance_factor
        
        # ~ validating the parameters
        # There are some parameters whose values we want to validate before starting to construct the 
        # the instance, because choosing the incorrect values for some parameters will lead to uninformative errors 
        # down the line.
        assert importance_mode in self.IMPORTANCE_MODES, f'importance_mode has to be one of {self.IMPORTANCE_MODES}'
        assert prediction_mode in self.PREDICTION_MODES, f'prediction_mode has to be one of {self.PREDICTION_MODES}'
        if self.importance_factor > 0 and prediction_mode == 'regression':
            assert num_channels == 2, 'for regression explanations, num_channels must be 2 (negative & positive)!'
        if self.importance_factor > 0 and prediction_mode == 'classification':
            assert num_channels == self.out_dim, 'for classification explanations, num_channels must be number of outputs!'
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.units = units
        self.hidden_units = hidden_units 
        self.use_bias = use_bias
        self.layer_version = layer_version
        
        self.importance_units = importance_units
        self.projection_units = projection_units
        self.importance_mode = importance_mode
        self.num_channels = num_channels
        self.importance_factor = importance_factor
        self.importance_offset = importance_offset
        self.importance_target = importance_target
        self.regression_margin = regression_margin
        # :attr regression_split:
        #       Where regression targets are split into the negative (channel 0) and positive
        #       (channel 1) explanation channel. None (the default, original behaviour) splits each
        #       batch at its own mean, so evidence is judged relative to the average sample: a
        #       substructure that raises the target, but less than average, lands in the negative
        #       channel. A float fixes the split at that value instead, e.g. 0 when 0 means "no
        #       effect", and also fixes the regression reference (the output bias that remains when
        #       every channel is ablated) at that value instead of the running mean. With a noisy
        #       target, combine it with regression_margin: samples within that band around the split
        #       are treated as having no evidence, and the difference_margin objective then pushes
        #       both of their channels towards zero.
        self.regression_split = regression_split
        # :attr graph_attr_dim:
        #       Number of graph-level input features per graph (data.graph_attr, shape (B, D)), for
        #       example the standardised size of a molecule. 0 (the default) is the original model.
        #       The features never pass through the node masks: they are neither explained nor
        #       ablated, so a channel ablation leaves them intact.
        # :attr graph_attr_mode:
        #       'concat' appends them to the input of the final dense layers, next to the pooled
        #       channel embeddings, so the network can condition on them (including interactions
        #       with the channels). 'offset' adds a small separate network of them to the output,
        #       a purely additive path that cannot interact with the channels.
        self.graph_attr_dim = graph_attr_dim
        self.graph_attr_mode = graph_attr_mode
        self.sparsity_factor = sparsity_factor
        # :attr explanation_objective:
        #       'pooled_bce' is the original: drive a per-channel SUM of importances to a constant
        #       setpoint. Because it only sees the sum, it is invariant to spreading the same total
        #       mass over more nodes, so it constrains how much is highlighted and never where.
        #       'difference_margin' instead requires only that the on-channel exceed the off-channel
        #       by a margin scaled to how far the target sits from the running mean - a ONE-SIDED
        #       condition that can be satisfied, after which it stops pulling and leaves the
        #       allocation to the prediction and spread terms.
        self.explanation_objective = explanation_objective
        # :attr difference_margin_scale:
        #       The constant 'a' in margin = a * |y - mean| / std. Deliberately a constant and not
        #       learned: a learned margin has a monotonically positive gradient, so the model would
        #       simply drive it to zero and switch the objective off.
        self.difference_margin_scale = difference_margin_scale
        # :attr difference_margin_class_weights:
        #       Classification only: one weight per class for the margin term of the
        #       difference-margin objective. None (the default) weighs every class with 1, the
        #       behaviour so far.
        #
        #       The margin asks the channel of a graph's TRUE class to lead the strongest other
        #       channel by a constant, whatever the graph looks like. That presumes every class has
        #       something to point at. A class that is the ABSENCE of a pattern does not - in
        #       mutagenicity, non-mutagenic means that no alert is present - and the margin then
        #       demands a mask of fixed size for evidence that does not exist: measured, 7 to 10
        #       atoms marked non-mutagenic per non-mutagenic molecule, most of which do not change
        #       the prediction when switched off. A weight of 0 for such a class removes the demand
        #       for it; its graphs are still subject to the off-channel term, so the other classes'
        #       channels are still pushed to zero on them.
        self.difference_margin_class_weights = difference_margin_class_weights
        # :attr spread_factor:
        #       Weight of the spread penalty, which charges for how widely the mask's mass is
        #       distributed rather than for how much of it there is. A penalty on total mass alone
        #       cannot distinguish 1.0 on four nodes from 0.5 on eight - both cost the same - so it
        #       does nothing about a mask that finds the right region and then smears over its
        #       neighbourhood. This term breaks that tie.
        #       Intended as a tie-breaker, not an objective: keep it small enough that the
        #       prediction loss always wins, so that on datasets whose explanations are genuinely
        #       diffuse the mask is free to stay broad.
        self.spread_factor = spread_factor
        # :attr polar_factor:
        #       Weight of the polarization term, which penalises x*(1-x) on the RAW attention and so
        #       pushes every value toward either 0 or 1.
        #
        #       It exists because nothing else constrains the raw scale at all. Every other term
        #       operates on node_importance_norm, which divides by the per-graph maximum, so the
        #       absolute magnitude cancels out of the losses and is free to drift. That is invisible
        #       during training and then matters twice over: the visualisations plot raw importance,
        #       and the concept-extraction pipeline binarises explanations at raw > 0.5. A run whose
        #       masks are structurally correct can therefore be unusable downstream simply because
        #       its values settled around 0.3 - measured, one arm reached recall 0.99 at a threshold
        #       of 0.1 while reading 0.083 at 0.5.
        #
        #       Polarizing rather than anchoring the peak is the deliberate choice: it fixes the
        #       scale as a side effect of making every value decisive, so the mask means the same
        #       thing whatever threshold is applied to it.
        #
        #       The risk is that the term is SYMMETRIC. A node sitting at 0.3 is pushed to 0 exactly
        #       as readily as to 1, and which way it goes is decided by the other terms. For the
        #       marginal nodes this whole line of work has been about - the green vertex of a ring,
        #       which has repeatedly sat right at the boundary - that could as easily finish the job
        #       as undo it. Worth watching rather than assuming.
        self.polar_factor = polar_factor
        # :attr rdt_factor:
        #       Weight of the RDT-fidelity term: replace everything OUTSIDE the explanation with
        #       random draws from the data distribution and require the prediction to survive.
        #
        #       This is the in-distribution counterpart of the subgraph term, and the difference
        #       matters more than it sounds. Restricting the computation to the mask cuts the graph
        #       down to a few percent of its edges, producing an input unlike anything the model was
        #       trained on; its output there is arbitrary, the reconstruction target is
        #       unachievable, and the resulting gradient destabilised training - measured, both the
        #       reconstruction loss and the prediction loss rose together and R2 fell from 0.90 to
        #       0.75. Substituting random values from the dataset instead keeps the node count,
        #       the degree distribution and the feature statistics intact, so the perturbed graph
        #       stays on-manifold and the model can actually process it.
        #
        #       It also happens to match how this project's synthetic data was generated - random
        #       colour graphs with motifs seeded into them - so randomising the non-explanation part
        #       yields another valid graph carrying the same motif, whose value genuinely should be
        #       unchanged.
        #
        #       For the case that motivated all of this it does the right thing without any
        #       hand-written rule. Leave the green vertex of a ring out of the mask and its colour
        #       gets randomised, which destroys the ring and moves the prediction; the only way to
        #       keep the prediction is to include the vertex. Randomising a halo node breaks
        #       nothing, so there is no pressure to include it.
        #
        #       The blend is soft and that is legitimate here, unlike the earlier attempt at gating
        #       message passing with the continuous mask. There the mask multiplied attention by a
        #       function of itself, which the model could satisfy by rescaling; here it interpolates
        #       between real and random FEATURES, which changes the input at any mask value.
        self.rdt_factor = rdt_factor
        # :attr rdt_samples:
        #       Number of independent random replacements averaged per step - the Monte Carlo
        #       estimate of the expectation in F(S) = E_{Z~N}[match(f(Y_S), f(X))].
        #
        #       This matters because the perturbation has two error sources with different
        #       structure. Randomising the surroundings can CREATE motifs by chance, which changes
        #       the graph's true value and makes the objective momentarily unsatisfiable; measured
        #       here, even a perfect mask sees a mean value change of 0.452 with only 70% of graphs
        #       unaffected, and the resulting floor matched the plateau observed with a single
        #       sample almost exactly. But that error is RANDOM - a different draw creates different
        #       spurious motifs, with varying sign, attached to different nodes.
        #
        #       Missing a genuinely necessary node is systematic instead. Every draw that
        #       randomises it destroys the same structure, in the same direction, by the same
        #       amount. So averaging over draws suppresses the accidental component while the real
        #       signal survives, which is precisely why the original formulation is an expectation
        #       rather than a single perturbation.
        #
        #       Note this sharpens the GRADIENT rather than lowering the loss: with MSE always
        #       positive, a perfect mask still scores near the floor, but the pull on a necessary
        #       node is consistent across samples where the pull on background nodes largely
        #       cancels.
        #
        #       The samples are evaluated as one replicated batch, so the cost is one forward pass
        #       on rdt_samples times the batch rather than that many separate passes.
        self.rdt_samples = rdt_samples
        # :attr rdt_mask_only:
        #       Whether the RDT gradient is allowed to reach ONLY the mask, by treating the network
        #       weights as constants during the perturbed forward pass.
        #
        #       Without this the term has two ways to be satisfied and only one of them is wanted.
        #       The loss backpropagates through a second forward pass, so its gradient reaches every
        #       weight in the model: it can protect the right nodes in the mask, or it can make the
        #       encoder and the prediction head robust to partially randomised inputs, which
        #       requires no change to the mask at all. The second route is almost certainly the
        #       cheaper one, so most of the pressure that was supposed to keep explanation elements
        #       alive was likely being spent teaching the network to tolerate noise instead.
        #
        #       Setting requires_grad False on the parameters for the duration of that forward pass
        #       makes them constants, so the only route from the loss back into the model is through
        #       the perturbed input, into the mask that produced it, and from there into the
        #       attention that produced the mask. Every unit of RDT gradient then lands on the thing
        #       it is meant to shape. The weights still receive their ordinary gradient from the
        #       prediction loss and from the mask path itself; what is removed is the shortcut.
        self.rdt_mask_only = rdt_mask_only
        # :attr rdt_use_raw:
        #       Whether the protective mask in the RDT blend is the RAW importance rather than the
        #       normalized one.
        #
        #       This closes a loophole that shows up as the mask's absolute scale collapsing while
        #       every metric that matters to the losses stays fine. RDT protects a node in
        #       proportion to its mask value, and with the normalized mask that value is raw divided
        #       by the per-graph maximum. To protect MORE nodes the model needs more of them near
        #       1.0 after normalization - and the cheapest way to get many values near the maximum
        #       is to lower the maximum toward the others rather than raise the others toward it. So
        #       a stronger RDT term actively compresses the raw range.
        #
        #       Measured: with the term at 0.3 the per-graph raw maximum sits at 0.902 with a median
        #       of 0.998, and 6.70 nodes per graph clear a 0.5 threshold. At 1.0 the maximum falls
        #       to 0.507 and only 4.70 nodes clear it. Same architecture, same everything else -
        #       the term's own strength is what shrinks the scale.
        #
        #       Blending on the raw importance removes the escape route entirely: protecting a node
        #       then requires its raw value to be near 1, and shrinking the peak stops protecting
        #       anything at all. It also means RDT operates on exactly the mask that gets reported,
        #       visualised and thresholded at 0.5 downstream, rather than on a rescaled proxy.
        self.rdt_use_raw = rdt_use_raw
        # :attr rdt_warmup:
        #       Fraction of training before the term begins. Defaults to zero - unlike the other
        #       annealed terms this one should be present from the start, because the sparsity term
        #       drives unused attention to zero early and an element whose attention has already
        #       collapsed has no gradient left to revive it. A term that arrives late finds parts of
        #       the graph already pruned beyond recovery.
        self.rdt_warmup = rdt_warmup
        # :attr rdt_ramp:
        #       Fraction of training over which the weight rises to rdt_factor, after which it is
        #       held. Kept long by default: the term is active from the first step, so the ramp is
        #       what stops it from dominating before the model can predict anything at all.
        self.rdt_ramp = rdt_ramp
        # :attr fidelity_subset_factor:
        #       Weight of the subset fidelity term. 0, the default, switches it off and leaves
        #       training exactly as before. Defined for regression with a negative and a positive
        #       channel and for classification with one channel per class.
        #
        #       The fidelity term checks the direction of a channel as a whole: switch the positive
        #       channel off and the prediction has to fall. Every other explanation term judges a
        #       channel by the side of the reference the whole graph is on. Nothing says what a
        #       single node does, and a channel can pass the whole-channel test while a part of it
        #       pulls the other way - measured on AqSolDB, switching off a single node of the
        #       positive channel RAISED the prediction for a third of the nodes marked in it. Those
        #       are nodes the prediction depends on (which is why the RDT term keeps them in the
        #       mask) that sit in the channel of their graph's side rather than of their own effect.
        #
        #       This term applies the fidelity test to random parts of a channel. For every graph
        #       one channel is drawn, a random subset of the nodes is switched off in that channel's
        #       pooling (node_mask, the same mechanism as the leave-one-out deviation), and the
        #       prediction has to move against the channel's direction: down when part of the
        #       positive channel is removed, up when part of the negative one is. For classification
        #       the fidelity of the removed part is the fall of the predicted PROBABILITY of the
        #       channel's class, not of its raw output. The raw output is the wrong quantity there:
        #       with the evidential loss a strongly negative output carries no evidence, the
        #       prediction ignores how it moves, and a test on raw outputs can be met for free by
        #       pushing a class into that range - measured on mutagenicity, the non-mutagenic output
        #       went to -8 within two epochs and every molecule was predicted mutagenic from then on.
        #       The loss is the mean of relu(-fidelity). A node whose term in a channel acts against
        #       that channel is thereby pushed out of it, or the model changes so that the term acts
        #       with it.
        #
        #       Meant to be combined with a lowered off_channel_factor, so that a node pushed out of
        #       the channel of its graph's side may be shown in the other one.
        self.fidelity_subset_factor = fidelity_subset_factor
        # :attr fidelity_subset_fraction:
        #       Probability with which a node is part of the subset that the subset fidelity term
        #       switches off. One node per graph is always included, so small graphs are tested too.
        #       Small values test nodes almost one at a time, which is what locates a single node
        #       pulling the wrong way; at 1.0 the term reduces to the whole-channel test.
        self.fidelity_subset_fraction = fidelity_subset_fraction
        # :attr off_channel_factor:
        #       Weight of the off-channel exclusivity term of the difference-margin objective, the
        #       term that pushes the pooled importance of the channel opposite to the graph's side
        #       (regression) or of the wrong classes (classification) to zero. 1, the default, is
        #       the behaviour of 1.6.0. Lowering it permits mass in the second channel; without
        #       another term that assigns nodes to channels (see fidelity_subset_factor) this has
        #       collapsed in earlier attempts, because it is also what holds background at the floor.
        self.off_channel_factor = off_channel_factor
        # :attr leave_one_out_fix:
        #       The leave-one-out fidelity computation masks a channel and re-runs the forward pass.
        #       Under 'shared' normalization the mask is applied BEFORE the maximum is taken, so
        #       ablating the channel that happened to own the graph's peak shrinks the denominator
        #       and silently amplifies every surviving channel. The measured deviation then mixes
        #       "removed channel k" with "rescaled channel j". When True the normalizer is computed
        #       from the unmasked importances and reused, so the ablation changes only what it is
        #       supposed to change. This affects a diagnostic, never training.
        self.leave_one_out_fix = leave_one_out_fix
        self.normalize_embedding = normalize_embedding
        self.attention_aggregation = attention_aggregation
        self.fidelity_factor = fidelity_factor
        
        self.contrastive_factor = contrastive_factor
        self.contrastive_noise = contrastive_noise
        self.contrastive_temp = contrastive_temp
        self.contrastive_beta = contrastive_beta
        self.contrastive_tau = contrastive_tau
        self.contrastive_units = contrastive_units
        self.contrastive_queue_size = contrastive_queue_size
        self.contrastive_momentum = contrastive_momentum
        self.contrastive_detach_importance = contrastive_detach_importance
        self.uniformity_factor = uniformity_factor
        self.uniformity_t = uniformity_t

        self.prediction_mode = prediction_mode
        self.prediction_factor = prediction_factor
        self.final_untis = final_units
        self.output_norm = output_norm
        self.label_smoothing = label_smoothing
        
        self.learning_rate = learning_rate
        self.lr_scheduler = lr_scheduler

        # The "hparams" attribute that a pl.LightningModule has anyways. This dict is used to store the hyper 
        # parameter configuration of the module so that it can be serialized and saved when creating a persistent 
        # model checkpoint file. When later loading that checkpoint file, these hyperparameters will then be used 
        # as the parameters of the constructor to re-construct the model object instance. So the string key names 
        # in this dict have to match the names of the constructor parameters.
        self.hparams.update({
            'node_dim':                 node_dim,
            'edge_dim':                 edge_dim,
            'units':                    units,
            'hidden_units':             hidden_units,
            'encoder_dropout_rate':     encoder_dropout_rate,
            'layer_version':            layer_version,
            'importance_units':         importance_units,
            'importance_mode':          importance_mode,
            'importance_factor':        importance_factor,
            'importance_offset':        importance_offset,
            'importance_target':        importance_target,
            'projection_units':         projection_units,
            'normalize_embedding':      normalize_embedding,
            'attention_aggregation':    attention_aggregation,
            'fidelity_factor':          fidelity_factor,
            'contrastive_factor':       contrastive_factor,
            'contrastive_noise':        contrastive_noise,
            'contrastive_temp':         contrastive_temp,
            'contrastive_beta':         contrastive_beta,
            'contrastive_tau':          contrastive_tau,
            'contrastive_units':        contrastive_units,
            'contrastive_queue_size':   contrastive_queue_size,
            'contrastive_momentum':     contrastive_momentum,
            'contrastive_detach_importance': contrastive_detach_importance,
            'final_units':              final_units,  
            'final_dropout_rate':       final_dropout_rate,
            'num_channels':             num_channels,
            'prediction_mode':          prediction_mode,
            'regression_reference':     regression_reference,
            'regression_margin':        regression_margin,
            'regression_split':         regression_split,
            'graph_attr_dim':           graph_attr_dim,
            'graph_attr_mode':          graph_attr_mode,
            # The baseline itself is not a hyperparameter: it is stored as files inside the checkpoint (see
            # AbstractGraphModel.save), and this marker only records that there has to be one.
            'baseline':                 'embedded' if self.baseline is not None else None,
            'label_smoothing':          label_smoothing,
            'class_weights':            class_weights,
            'output_norm':              output_norm,
            # Saved with the checkpoint so a reloaded model reconstructs the same explanation
            # behaviour. Without these a model trained under the redesigned objective would come
            # back with the defaults and quietly behave like the original.
            'explanation_objective':    explanation_objective,
            'difference_margin_scale':  difference_margin_scale,
            'difference_margin_class_weights': difference_margin_class_weights,
            'spread_factor':            spread_factor,
            'polar_factor':             polar_factor,
            'rdt_factor':               rdt_factor,
            'rdt_samples':              rdt_samples,
            'rdt_mask_only':            rdt_mask_only,
            'rdt_use_raw':              rdt_use_raw,
            'rdt_warmup':               rdt_warmup,
            'rdt_ramp':                 rdt_ramp,
            'fidelity_subset_factor':   fidelity_subset_factor,
            'fidelity_subset_fraction': fidelity_subset_fraction,
            'off_channel_factor':       off_channel_factor,
            'leave_one_out_fix':        leave_one_out_fix,
        })

        # ~ Graph encoder layers
        # The following section sets up all the layers for the graph encoder part of the network. This part 
        # consists of multiple multi-head attention layers that at the end produce the final node embedding 
        # representation
        
        # This layer will be applied to node input representations to embedd them into a higher dimensional 
        # space before passing that node embedding vector to the graph encoder layer for the actual message 
        # passing.
        self.lay_embedd = nn.Linear(
            in_features=node_dim,
            out_features=units[0]
        )
        
        # ~ explanation approximation layers
        
        if self.importance_target == 'node':
            in_features_ = node_dim
        elif self.importance_target == 'edge':
            in_features_ = 2 * node_dim + edge_dim
            
        self.lay_transform_1 = nn.Linear(
            in_features=in_features_,
            out_features=16,
            bias=True,
        )
        self.lay_transform_2 = nn.Linear(
            in_features=16,
            out_features=1,
            bias=False,
        )
        
        self.encoder_layers = nn.ModuleList()
        prev_features = units[0]
        # These are the activations that will be used on the result of the muli-head encoding. The important 
        # thing here is that we use a linear / identity activation for the very last layer since we dont want 
        # to restrict the expressiveness of the values which will ultimately become the graph embedding.
        activations = ['leaky_relu' for _ in units]
        activations[-1] = 'linear'
        for num_features, act in zip(units, activations):
            # Each layer in the encoder is a multi-head attention layer, where the number of parallel heads is 
            # also defined as the number of explanation "channels". The idea is that each of these channels captures 
            # different explanations - according to their pre-defined behavior.

            # 04.07.2024
            # Added the switch condition for the layer version. v2 is currently the newest version which contains 
            # some improvements over the v1 version, but we still want to keep the option to use the v1 version for 
            # compatibility.

            if layer_version == 'v1':
                
                def layer_func():
                    return GraphAttentionLayer(
                        in_dim=prev_features,
                        out_dim=num_features,
                        edge_dim=edge_dim,
                    )
                
            elif layer_version == 'v2':
                
                def layer_func():
                    return GraphAttentionLayerV2(
                        in_dim=prev_features,
                        out_dim=num_features,
                        edge_dim=edge_dim,
                        hidden_dim=hidden_units,
                        bn_momentum=bn_momentum,
                    )
                
            elif layer_version == 'v3':
                
                def layer_func():
                    return GraphAttentionLayerV3(
                        in_dim=prev_features,
                        out_dim=num_features,
                        edge_dim=edge_dim,
                        hidden_dim=hidden_units,
                        num_heads=3,
                    )
                
            lay = ParallelHeadAttention(
                [layer_func() for _ in range(num_channels)],
                activation=act,
            )
            
            prev_features = num_features
            self.encoder_layers.append(lay)
            
        # The last number of units in the graph encoder part determines the embedding dimension
        self.embedding_dim = prev_features
        
        # 13.04.24
        # Added the option to apply dropout to the message passing part of the encoder. This dropout will be 
        # applied to the node embeddings after each layer of the encoder (only during training). This dropout
        # will mask certain elements of these node embeddings from being propagated further through the network 
        # therefore promoting the network to learn more robust representations.
        self.lay_dropout_encoder = nn.Dropout(p=encoder_dropout_rate)
            
        # At the end of the graph encoder, the node embeddings for all the nodes are aggregated into one final 
        # graph embedding vector by doing an attention-weighted sum. That sum, and the max pooling of the edge
        # importances onto the nodes, go through _segment_sum and _segment_max rather than aggregation modules.
        self.lay_pool_mean = MeanAggregation()
        self.lay_pool_importance = SumAggregation()
            
        # ~ Importance/Attention Layers
        # The attention values for the final attention-weighted aggregation of the nodes is calculated from 
        # the node embeddings using an MLP. The layers of which are set up in the following section
        
        self.importance_layers = nn.ModuleList()
        prev_features = self.embedding_dim
        for num_features in importance_units:
            lay = nn.Linear(
                in_features=prev_features,
                out_features=num_features,
            )
            prev_features = num_features
            self.importance_layers.append(lay)
            
        # The last layer of the importance MLP has to match the number of importance channels since 
        # we want to generate one attention weight for each of channel.
        self.importance_layers.append(nn.Linear(
            in_features=prev_features,
            out_features=num_channels,
        ))
        
        # ~ Graph embedding projection
        # After the graph embeddigns were created as an attention-weighted sum of the node embeddings, 
        # that graph representation is additionally subjected to a projection MLP. The important 
        # part in this 
        
        self.channel_projection_layers = nn.ModuleList()
        for k in range(num_channels):
            
            layers = nn.ModuleList()
            prev_features = self.embedding_dim
            for num_features in projection_units:
                
                lay = nn.Sequential(
                    nn.Linear(in_features=prev_features,
                              out_features=num_features),
                    nn.SiLU(),
                    nn.LayerNorm(num_features),
                )
                prev_features = num_features
                layers.append(lay)
            
            self.channel_projection_layers.append(layers)
            
        self.embedding_dim = prev_features
            
        # ~ Dense Prediction layers
        
        self.dense_layers = nn.ModuleList()
        prev_features = self.embedding_dim * num_channels
        if graph_attr_dim > 0 and graph_attr_mode == 'concat':
            prev_features += graph_attr_dim
        # self.lay_dense_norm = nn.BatchNorm1d(prev_features, momentum=bn_momentum)
        for c, num_features in enumerate(final_units, start=1):
            
            if c == len(final_units):
                lay = nn.Sequential(
                    nn.Linear(in_features=prev_features, out_features=num_features),
                )
            else:
                lay = nn.Sequential(
                    nn.Linear(in_features=prev_features, out_features=num_features),
                    nn.SiLU(),
                    nn.LayerNorm(num_features),
                )
                
            prev_features = num_features
            self.dense_layers.append(lay)
            
        # 17.04.2024
        # In this variable we store the dimension of the target vector which is ultimately predicted 
        # as the main output of the model. For a classification task, for example, this is the number 
        # of possible classes.
        self.target_dim: int = final_units[-1]

        # The additive size path of graph_attr_mode 'offset'. Its last layer starts at zero, so the
        # model begins as the original one and has to earn any use of the features.
        if graph_attr_dim > 0 and graph_attr_mode == 'offset':
            self.lay_graph_offset = nn.Sequential(
                nn.Linear(graph_attr_dim, 32),
                nn.SiLU(),
                nn.Linear(32, final_units[-1]),
            )
            nn.init.zeros_(self.lay_graph_offset[-1].weight)
            nn.init.zeros_(self.lay_graph_offset[-1].bias)

        self.lay_act = nn.SiLU()
        
        self.lay_mask_expansion = MaskExpansionLayer()
        
        self.projection_layers = nn.ModuleList()
        for k in range(num_channels):
            lay = nn.Sequential(
                nn.Linear(in_features=self.embedding_dim, out_features=512),
                nn.BatchNorm1d(512),
                nn.SiLU(),
                nn.Linear(in_features=512, out_features=contrastive_units),
            )
            self.projection_layers.append(lay)

        # MoCo momentum projection layers: deep copy of projection_layers, no gradients
        self.projection_layers_momentum = copy.deepcopy(self.projection_layers)
        for param in self.projection_layers_momentum.parameters():
            param.requires_grad = False

        # MoCo momentum copies of channel projection layers
        self.channel_projection_layers_momentum = copy.deepcopy(self.channel_projection_layers)
        for param in self.channel_projection_layers_momentum.parameters():
            param.requires_grad = False

        # MoCo queues: one per channel, shape (contrastive_units, queue_size)
        for k in range(num_channels):
            self.register_buffer(
                f'queue_{k}',
                F.normalize(torch.randn(contrastive_units, contrastive_queue_size), dim=0)
            )
        self.register_buffer('queue_ptr', torch.zeros(num_channels, dtype=torch.long))

        # Uniformity queues: store raw graph embeddings per channel for the uniformity loss.
        # These are separate from the MoCo queues (which store projected embeddings).
        # Shape: (embedding_dim, queue_size) per channel — same queue size as MoCo.
        for k in range(num_channels):
            self.register_buffer(
                f'unif_queue_{k}',
                F.normalize(torch.randn(self.embedding_dim, contrastive_queue_size), dim=0)
            )
        self.register_buffer('unif_queue_ptr', torch.zeros(num_channels, dtype=torch.long))

        self.lay_final_dropout = nn.Dropout(p=final_dropout_rate)
        
        # Note that the the final activation (aka output activation) does NOT change depending on the 
        # prediction mode being regression or classification - the output activation will be the identify 
        # (aka linear) function in either case. This is intuitively correct for the regression case, but
        # for the multi-class classification case one would expect the softmax function. However, the model 
        # will output the classification LOGITS and the loss function will apply the softmax function 
        # internally.
        # This is important to keep in mind because a forward pass of the model will return the classification
        # logits and not the class probabilities. If the class probabilities are needed, the softmax function
        # has to be applied manually after the forward pass.
        self.lay_act_final = nn.Identity()
                
        # ~ regression mean
        self.n_samples = torch.zeros((1, ))
        self.running_mean = torch.zeros((final_units[-1], ))
        self.regression_reference = torch.nn.Parameter(
            torch.zeros((final_units[-1], )),
            requires_grad=False,
        )
        
        # ~ Training Loss
        # Since this model supports both regression and classification, the loss function will have to be 
        # setup accordingly.
        # For a regression task, we use the mean squared error (MSE) loss function.
        # For a classification task, we use the cross entropy loss function.
        
        # 02.07.2024
        # Changed the "reduction" of all the prediction losses to "none" and then applying the mean reduction
        # over the individual losses manually in the train_step to optionally support sample weights for 
        # the individual samples in the batch.
        
        if self.prediction_mode == 'regression':
            self.loss_pred = nn.MSELoss(
                reduction='none'
            )
            
        elif self.prediction_mode == 'classification':
            # 13.04.24
            # Added the "class_weights" parameter as an additional argument during the construction of the 
            # cross entropy loss. This parameter can be used to assign different weights to the different 
            # classes that may appear during training.
            
            # self.loss_pred = nn.CrossEntropyLoss(
            #     # label_smoothing=label_smoothing,
            #     weight=torch.tensor(class_weights) if class_weights is not None else None,
            #     reduction='none',
            # )
            self.loss_pred = EvidentialLoss(
                num_classes=self.out_dim,
                reduction='none',
            )
            
        elif self.prediction_mode == 'bce':
            # 14.06.24
            # In some edge cases we don't actually want / cant use a multi-class classification interpretion 
            # of the prediction task, but actually want to predict mutliple binary classification tasks at 
            # the same time (allow two outputs to be active).
            # In this case we can do BCE loss on every output independently.
            self.loss_pred = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(class_weights) if class_weights is not None else None,
                reduction='none',
            )
            
        # TODO: comment
        MveMixin.__init__(self)
            
    # ~ segment reductions
    # Every segment reduction in "forward" goes through these two methods rather than calling
    # scatter / the aggregation layers directly. The default implementations below ARE the direct
    # calls, so behaviour is unchanged - the indirection exists so that the ONNX exporter can swap
    # in implementations that lower to the ScatterND operator, which is the only scatter op that
    # ONNX Runtime Web's WebGPU backend implements. See torch/export/scatter_ops.py.

    def _segment_max(self,
                     src: torch.Tensor,
                     index: torch.Tensor,
                     dim_size: t.Optional[int] = None,
                     ) -> torch.Tensor:
        """
        Max-reduces the rows of ``src`` into the segments given by ``index``.

        A ``dim_size`` of None lets the number of segments be inferred from ``index``.
        """
        return scatter(src, index, dim=0, dim_size=dim_size, reduce='max')

    def _segment_sum(self,
                     src: torch.Tensor,
                     index: torch.Tensor,
                     dim_size: t.Optional[int] = None,
                     ) -> torch.Tensor:
        """
        Sums the rows of ``src`` into the segments given by ``index``.

        A ``dim_size`` of None lets the number of segments be inferred from ``index``.
        """
        return scatter(src, index, dim=0, dim_size=dim_size, reduce='sum')

    def forward(self,
                data: Data,
                node_mask: t.Optional[torch.Tensor] = None,
                node_importance_overwrite: t.Optional[torch.Tensor] = None,
                node_feature_mask: t.Optional[torch.Tensor] = None,
                stop_importance_grad: bool = False,
                edge_importance_overwrite: t.Optional[torch.Tensor] = None,
                num_graphs: t.Optional[int] = None,
                ) -> t.Dict[str, torch.Tensor]:
    
        node_input, edge_input, edge_index = data.x, data.edge_attr, data.edge_index

        # Fix edge_attr / edge_index size mismatch that can occur in some datasets.
        # Modify data.edge_attr in-place so all downstream code sees consistent sizes.
        num_edges_idx = edge_index.size(1)
        num_edges_attr = edge_input.size(0)
        if num_edges_attr != num_edges_idx:
            if num_edges_attr > num_edges_idx:
                edge_input = edge_input[:num_edges_idx]
            else:
                pad = torch.zeros(num_edges_idx - num_edges_attr, edge_input.size(1),
                                  device=edge_input.device)
                edge_input = torch.cat([edge_input, pad], dim=0)
            data.edge_attr = edge_input

        node_input = torch.where(torch.isinf(node_input), torch.zeros_like(node_input), node_input) # workaround for infinity values
        
        # node_embedding: (B * V, num_features_0)
        node_embedding = self.lay_embedd(node_input)
        # node_embedding: (B * V, num_features_0, num_channels)
        node_embedding = torch.stack([node_embedding for _ in range(self.num_channels)], axis=-1)
        
        node_embeddings = []
        
        # In this list we are going to store all the edge attention tensors "alpha" for the 
        # individual layers.
        alphas: t.List[nn.Module] = []

        for lay in self.encoder_layers:
            
            # Each layer of the graph encoder part is supposed to be based on the ``AbstractAttentionLayer``
            # base class, which determines that it must return a tuple (node_embedding, alpha) where node_embedding
            # is the new node embedding vector that was created by the layer's main transformation and alpha is a 
            # vector of edge attention LOGITS that was used during this transformation.
            
            # node_embedding: (B * V, N)
            # alpha: (B * E, K)
            node_embedding, alpha = lay(
                x=node_embedding, 
                edge_index=edge_index,
                edge_attr=edge_input,
                edge_weights=edge_importance_overwrite,
                return_attention_weights=True
            )
            # applying the dropout to the node embedding after each layer
            # this will NOT change the shape of the embedding.
            node_embedding = self.lay_dropout_encoder(node_embedding)
            
            node_embeddings.append(node_embedding)
            alphas.append(alpha)
            
        # edge_importance: (B * E, K, L)
        edge_importance = torch.stack(alphas, dim=-1)
        edge_importance = F.sigmoid(edge_importance)
  
        # 03.04.2024
        # Previously the edge importance was aggregated by summing up the individual attention values
        # across the layers. However, I think this may not be the optimal way to aggregate the attention
        # for every possible dataset. Therefore added the option to configure the method in which the 
        # attention values are aggregated.
        # The question of whether there is one universally best way to aggregate the attention values
        # is still open. However, currently the "min" aggregation seems the most promising for generating 
        # the most sparse explanation masks and the lowest explanation loss.
        if self.attention_aggregation == 'sum':
            edge_importance = torch.sum(edge_importance, dim=-1)
        elif self.attention_aggregation == 'mean':
            edge_importance = torch.mean(edge_importance, dim=-1)
        elif self.attention_aggregation == 'max':
            edge_importance = torch.amax(edge_importance, dim=-1)
        elif self.attention_aggregation == 'min':
            edge_importance = torch.amin(edge_importance, dim=-1)
        
        # edge_importance: (B * E, K)
        # After the aggregation we have reduced the shape of this tensor by one dimension - the last 
        # dimension which previously was the number of message passing layers. No matter which aggregation
        # was used, the values are still technically attention LOGITS. To now calculate the actual attention
        # values we need to apply the sigmoid function to obtain values in the range of [0, 1].
        #edge_importance = F.sigmoid(edge_importance)
        #edge_importance = softmax(edge_importance, data)
        
        # edge_importance_pooled: (B * V, K)
        # Use size=num_nodes to ensure output matches data.batch even when
        # some nodes have no edges (isolated nodes).
        num_nodes = node_input.size(0)
        edge_importance_pooled = 0.5 * (
            self._segment_max(edge_importance, edge_index[0], dim_size=num_nodes) +
            self._segment_max(edge_importance, edge_index[1], dim_size=num_nodes)
        )
            
        # ~ importance masks / explanations
        node_importance = edge_importance_pooled
        
        # TODO
        if stop_importance_grad:
            node_importance = node_importance.detach()
            edge_importance = edge_importance.detach()
        
        # Kept before the ablation mask is applied so that the normalizer below can be computed
        # from the unmasked importances. See the leave_one_out_fix attribute: normalizing after
        # the mask lets an ablation of one channel rescale the others.
        node_importance_unmasked = node_importance

        if node_mask is not None:
            node_importance = node_importance * node_mask

        if node_importance_overwrite is not None:
            node_importance = node_importance_overwrite
            node_importance_unmasked = node_importance_overwrite
            
        # ~ importance node masking
        # One key step in the MEGAN architecture ist that the attention weights are not simply the edge 
        # attention values during the message passing steps, but at the same time these attention values 
        # are also being used in the global aggregation step as the weights of the global weighted 
        # pooling operation. Specifically, we have one attention weight for every node and every channel 
        # which is a value between 0 and 1. In the global sum aggregation step that turns the individual 
        # node embeddigns into one single graph embedding, the node features of a node are multiplied by 
        # the according value. Therefore, if a value is small ~0 then that node DOES NOT contribute 
        # information towards the channel's graph embedding. In other words, each channel's graph embedding 
        # (approximately) only contains information about the highlighted subgraphs!
            
        # ~ normalization & thresholding, 09.07.24
        # The node importance is just the edge importance (attention values) mapped to the nodes via a 
        # mean message aggregation function. Previously, we just used this raw value to multiply with 
        # the node embeddings. This has the problem that the rest of the network can over time adapt 
        # the the overall scale of the importance values. So even if all the importance values are 
        # actually really low values on an absolute scale, the node embeddings can just generally become 
        # larger by that same factor which can lead to misleading interpretations.
        
        # Here we normalize the node importances w.r.t. to the highest node importance value found 
        # in each graph (across all channels). So after the normalization, the highest value is guaranteed 
        # to be 1.0 and all other values are lower than that but maintain its relative scale. We also 
        # apply a thresholding where all values below 0.25 are effectively set to zero. This helps 
        # to reduce the noise in the graph explanation.
         
        # We need the scatter functionality to find the maximum value across a graph!
        # max_values: (B, K)
        #max_values = torch_scatter.scatter_max(node_importance, data.batch, dim=0)[0]
        # The source of the normalizer is the unmasked importance whenever an ablation mask is in
        # play, so that zeroing one channel cannot change the scale the others are divided by.
        norm_source = (node_importance_unmasked
                       if (self.leave_one_out_fix and node_mask is not None)
                       else node_importance)
        max_values = self._segment_max(norm_source, data.batch, dim_size=num_graphs)
        # max_values: (B, K)
        # One denominator per graph, shared by every channel. A per-channel variant was tried and
        # was harmful: giving each channel its own scale collapsed whichever channel was working.
        # max_values: (B, 1)
        max_values = torch.amax(max_values, dim=-1, keepdim=True)
        max_values = torch.where(max_values < 0.01, torch.ones_like(max_values) * 1e9, max_values)
        max_values = max_values[data.batch]
        # node_importance_norm: (B * V, K)
        node_importance_norm = node_importance / max_values
        # An important detail here is that we dont actually set the values below 0.25 to 0 but rather just 
        # scale them down by a certaion factor. This is important to maintain a proper gradient also 
        # through that computational branch!
        node_importance_norm = torch.where(node_importance_norm < 0.1, node_importance_norm * 0.01, node_importance_norm)
            
        # ~ normalization & thresholding for edge importance
        # Similar to node importance, we normalize the edge importance w.r.t. the highest edge importance value found 
        # in each graph (across all channels). This ensures that the highest value is 1.0 and all other values are lower 
        # but maintain their relative scale. We also apply a thresholding where all values below 0.25 are effectively set to zero.

        # max_edge_values: (B, K)
        #max_edge_values = torch_scatter.scatter_max(edge_importance, data.batch[edge_index[0]], dim=0)[0]
        max_edge_values = self._segment_max(edge_importance, data.batch[edge_index[0]], dim_size=num_graphs)
        # max_edge_values: (B, K)
        # Kept consistent with the node path - normalizing nodes per channel while still normalizing
        # edges across channels would leave the same coupling in place on the edge masks.
        # max_edge_values: (B, 1)
        max_edge_values = torch.amax(max_edge_values, dim=-1, keepdim=True)
        max_edge_values = torch.where(
            max_edge_values < 0.01, torch.ones_like(max_edge_values) * 1e9, max_edge_values,
        )
        # edge_importance_norm: (B * E, K)
        edge_importance_norm = edge_importance / max_edge_values[data.batch[edge_index[0]]]
        # Apply thresholding
        edge_importance_norm = torch.where(edge_importance_norm < 0.1, edge_importance_norm * 0.01, edge_importance_norm)
            
        # ~ graph embedding & projection
        # As previously introduced, the graph embedding is calculated as the result of an 
        # importanced-weighted sum of the node embeddings. This is done for each channel separately.
        # Therefore the result of the global aggregation process is a set of K different graph embedding 
        # vectors.
        # In a second step, these graph embeddings are individually *projected*. This means that the 
        # graph embedding for each channel is mapped into a (normally) higher dimensional space 
        # with a feed forward network. Each channel thereby has it's own projection network. This is 
        # done to allow the different channels to develop different representations and to further 
        # reduce the correlation between them (which exists because of the shared node embeddings). 
        # The final projected graph embedding is additionally L2-normalized aka projected onto a 
        # high-dimensional unit sphere. This is done to support the vector product as a similarity
        # measure between the graph embeddings.
            
        graph_embedding_channels = []
        for k, layers in enumerate(self.channel_projection_layers):
            # node_embedding: (B * V, D)
            node_embedding_ = node_embedding[:, :, k]
            #node_embedding_ = torch.sum(node_embedding, dim=-1)
            
            node_embedding_ = node_embedding_ * node_importance_norm[:, k].unsqueeze(-1)
            if node_feature_mask is not None:
                node_embedding_ *= node_feature_mask[:, k].unsqueeze(-1)
            
            graph_embedding_ = self._segment_sum(node_embedding_, data.batch, dim_size=num_graphs)

            # The following layers implement the projection feed forward network for 
            # the individual channels.
            if len(layers) != 0:
                
                for lay in layers[:-1]:
                    graph_embedding_ = lay(graph_embedding_)
                    #graph_embedding_ = self.lay_act(graph_embedding_)
                    
                    graph_embedding_ = self.lay_dropout_encoder(graph_embedding_)
            
                graph_embedding_ = layers[-1](graph_embedding_)
            
            if self.normalize_embedding:
                # F.normalize will apply a transformation on the embedding so that all the embedding 
                # vectors have a constant norm == 1. This makes it possible to use the vector product
                # directly as the cosine similarity measure between two vectors.
                graph_embedding_ = F.normalize(graph_embedding_)
                
            graph_embedding_channels.append(graph_embedding_)
            
        # graph_embedding: (B, D, K)
        graph_embedding = torch.stack(graph_embedding_channels, dim=-1)
        
        # output: (B, D * K)
        graph_attr = None
        output_inputs = list(graph_embedding_channels)
        if self.graph_attr_dim > 0:
            graph_attr = getattr(data, 'graph_attr', None)
            assert graph_attr is not None, (
                'this model has graph_attr_dim > 0, so every graph needs "graph_attributes"')
            graph_attr = graph_attr.to(node_input.dtype)
            if self.graph_attr_mode == 'concat':
                output_inputs.append(graph_attr)
        output = torch.cat(output_inputs, dim=-1)
        
        # ~ final prediction network
        # At the end of the projection step, the result is a set of K D-dimensional graph embedding 
        # vectors. These are then concatenated into one single vector of shape (B, D * K) and passed
        # as input to the final prediction feed-forward network, which will transform that vector 
        # to the final output shape.
        
        #output = self.lay_dense_norm(output)
        for lay in self.dense_layers[:-1]:
            output = lay(output)    
            #output = self.lay_act(output)
            
            output = self.lay_final_dropout(output)
            
        # output: (B, O)
        output = self.dense_layers[-1](output)

        # The purely additive size path of graph_attr_mode 'offset'.
        if graph_attr is not None and self.graph_attr_mode == 'offset':
            output = output + self.lay_graph_offset(graph_attr)

        # We basically want to use the regression reference as a preset for the output 
        # bias of the prediction.
        if self.prediction_mode == 'regression':
            output += self.regression_reference
            pass
            
        # 16.04.24
        # For classification models there is the option to define an output normalization. In this 
        # case the output logits will be l2 normalized aka projected onto a unit sphere with the 
        # radius defined by "self.output_norm"
        # This type of logits normalization is supposed to address the problem of model overconfidence
        # by using this output norm, a model can (a) only reach a certain maxium confidence level and 
        # (b) the confidence level will be distributed more evenly across the classes since the class 
        # is now only determined by the angle of the logit vector and no longer by it's length.
        if self.output_norm:
            output = self.output_norm * F.normalize(output, dim=-1)
            
        info = {
            'graph_output': output,
            'graph_embedding': graph_embedding,
            'node_embedding': node_embedding,
            'node_importance': node_importance,
            'node_importance_norm': node_importance_norm,
            'edge_importance': edge_importance,
            'edge_importance_norm': edge_importance_norm,
        }
        
        # With a baseline the output above is the residual. The prediction for the property itself is the sum.
        if self.baseline is not None:
            baseline_value = getattr(data, 'baseline', None)
            if baseline_value is not None:
                baseline_value = baseline_value.view(-1, self.out_dim).to(output.dtype)
                info['graph_baseline'] = baseline_value
                info['graph_total'] = output + baseline_value
        
        if hasattr(self, 'after_forward'):
            info = self.after_forward(data, info)
        
        return info

    # == global baseline ==

    @staticmethod
    def _checked_baseline(baseline: t.Any, prediction_mode: str, out_dim: int) -> GlobalBaseline:
        if isinstance(baseline, str):
            raise BaselineError(
                'this model was saved with a global baseline, but the baseline files were not found. Load the '
                'checkpoint with Megan.load(path), which reads them from the file. A checkpoint is written with '
                'its baseline by model.save(path), not by torch.save.'
            )
        if not isinstance(baseline, GlobalBaseline):
            raise BaselineError(f'baseline has to be a GlobalBaseline, got {type(baseline).__name__}')
        if not baseline.is_fitted:
            raise BaselineError('the baseline has to be fitted before it can be given to a model, call baseline.fit()')
        if prediction_mode != 'regression':
            raise BaselineError('a global baseline is only supported for regression models')
        if out_dim != 1:
            raise BaselineError(f'a global baseline predicts a single target, but the model has {out_dim} outputs')
        return baseline

    def _targets(self, data: Data) -> torch.Tensor:
        """
        The targets that the network is trained on, shape (B, O): the labels ``data.y``, minus the baseline
        prediction ``data.baseline`` if the model has a baseline.
        """
        targets = data.y.view(-1, self.out_dim)
        if self.baseline is None:
            return targets

        baseline_value = getattr(data, 'baseline', None)
        if baseline_value is None:
            raise BaselineError(
                'this model has a global baseline, so every batch needs the baseline prediction as '
                '"baseline". Build the data with data_list_from_graphs(graphs, baseline=model.baseline).'
            )
        return targets - baseline_value.view(-1, self.out_dim).to(targets.dtype)

    def forward_graphs(self, graphs: List[tv.GraphDict], batch_size: int = 256) -> List[dict]:
        """
        See ``AbstractGraphModel.forward_graphs``. For a model with a global baseline, ``graph_output`` of each
        result is the total prediction of the property, and ``graph_baseline`` and ``graph_residual`` hold its
        two parts. The node and edge importances explain ``graph_residual``.
        """
        results = super().forward_graphs(graphs, batch_size=batch_size)
        if self.baseline is not None:
            for result in results:
                result['graph_residual'] = result['graph_output']
                result['graph_output'] = result.pop('graph_total')
        return results

    def predict_graphs(self,
                       graphs: List[tv.GraphDict],
                       batch_size: int = AbstractGraphModel.BATCH_SIZE,
                       residual: bool = False,
                       ) -> np.ndarray:
        """
        See ``AbstractGraphModel.predict_graphs``.

        :param residual: For a model with a global baseline: return only the part that the network learned
            instead of the total prediction. A model without baseline returns the same in both cases.
        """
        results = self.forward_graphs(graphs, batch_size=batch_size)
        key = 'graph_residual' if (residual and self.baseline is not None) else 'graph_output'
        return np.stack([result[key] for result in results], axis=0)
        
    def _regression_split_value(self, out_true: torch.Tensor) -> torch.Tensor:
        """
        The value at which regression targets are split into the negative and positive
        explanation channel: the batch mean by default, or the fixed ``regression_split``.
        """
        if self.regression_split is None:
            return out_true.mean()
        return torch.tensor(float(self.regression_split), dtype=out_true.dtype, device=out_true.device)

    def training_step(self, data: Data, batch_idx):
        
        batch_size = np.max(data.batch.cpu().numpy()) + 1
        
        # out_pred: (B, O)
        out_true = self._targets(data)
        
        # 07.08.24
        # ~ updating running mean
        # The most recent changes to the explanation training routine replaced the global use of the 
        # regression reference by just splitting each batch according to it's median locally. However, 
        # the regression reference is still important for the actual output of the model - if the model 
        # output is not symmetrically centered around the mean value, this can affect the fidelity calculation 
        # therefore we implement the regression reference as a running mean over all the batches here.
        
        if self.prediction_mode == 'regression':

            batch_size_ = torch.amax(data.batch) + 1
            batch_mean = torch.mean(out_true, dim=0)
            
            # The count has to include the current batch before it weights the update. The update
            # used to come first, with the count starting at one, so the first batch set the
            # reference to batch_size times the batch mean.
            self.n_samples += batch_size_
            self.running_mean += (batch_mean - self.running_mean) * (batch_size_ / self.n_samples)
            
            if self.regression_split is None:
                self.regression_reference.data.copy_(self.running_mean)
            else:
                self.regression_reference.data.fill_(float(self.regression_split))
        
        # Conforming to the AbstractGraphModel, the "forward" method that is being invoked here 
        # returns a dictionary structure, whose values are torch tensor object that are somehow 
        # produced by the forward pass of the model.
        try:
            info: dict = self(data)
        except RuntimeError as exc:
            print(f'Runtime Error: {exc}')
            return torch.tensor(0.0, requires_grad=True)
        
        loss_pred = self.training_prediction(
            data=data,
            info=info,
            batch_size=batch_size,
        )

        # ~ polarization
        # Push the RAW attention toward 0 or 1. See polar_factor: the raw scale is otherwise
        # unconstrained, because every other term sees only the normalized mask.
        loss_polar = torch.tensor(0.0, device=data.y.device)
        if self.polar_factor != 0:
            ni_raw = info['node_importance']
            ei_raw = info['edge_importance']
            loss_polar = (
                (ni_raw * (1.0 - ni_raw)).mean() + (ei_raw * (1.0 - ei_raw)).mean()
            )

        self.log(
            'loss_polar', loss_polar.detach().cpu(),
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        # ~ RDT fidelity
        # Replace everything outside the explanation with random draws from the data distribution
        # and require the prediction to survive. See the rdt_factor attribute.
        loss_rdt = torch.tensor(0.0, device=data.y.device)
        rdt_weight = 0.0
        if self.rdt_factor != 0:
            max_epochs = getattr(getattr(self, 'trainer', None), 'max_epochs', None)
            rdt_weight = self.rdt_factor
            if max_epochs and (self.rdt_warmup > 0 or self.rdt_ramp > 0):
                progress = self.current_epoch / max(1, max_epochs - 1)
                if progress < self.rdt_warmup:
                    rdt_weight = 0.0
                elif progress < self.rdt_warmup + self.rdt_ramp:
                    rdt_weight = self.rdt_factor * (
                        (progress - self.rdt_warmup) / max(1e-6, self.rdt_ramp)
                    )

        if rdt_weight > 0:
            # The noise pool is the batch's own node features, permuted. That is in-distribution by
            # construction and costs nothing to build. Whole ROWS are sampled rather than individual
            # entries, which matters for one-hot features such as the colours here - drawing each
            # component independently would produce colours that do not exist in the data.
            # The UNION of the channel masks, not one channel at a time. With signed channels,
            # keeping only the positive channel and randomising the rest would destroy the negative
            # motifs, and the prediction then genuinely should change - so a per-channel version
            # would be demanding something false. The union states the property actually wanted:
            # the explanation AS A WHOLE has to be enough to sustain the prediction.
            # Raw or normalized - see rdt_use_raw. With the normalized mask the model can protect
            # more nodes by lowering the per-graph maximum instead of raising the others, which
            # compresses the reported scale; the raw mask removes that route.
            mask = (info['node_importance'] if self.rdt_use_raw
                    else info['node_importance_norm']).amax(dim=-1, keepdim=True)

            # Several independent replacements, averaged - the Monte Carlo estimate of the
            # expectation. See rdt_samples: accidental motif creation is random and cancels across
            # draws, while a genuinely missing node is destroyed in the same way by every draw.
            n_nodes = data.x.shape[0]

            # Treat the weights as constants for the perturbed pass, so the only route from this
            # loss back into the model is through the mask. See rdt_mask_only: otherwise the term
            # can be satisfied by making the network noise-robust, which does not move the mask at
            # all and is the cheaper option.
            params = [p for p in self.parameters() if p.requires_grad]
            if self.rdt_mask_only:
                for p in params:
                    p.requires_grad_(False)
            try:
                losses = []
                for _ in range(max(1, self.rdt_samples)):
                    perm = torch.randperm(n_nodes, device=data.x.device)
                    data_pert = data.clone()
                    # The mask carries gradient; data.x and the permuted copy do not. So the graph
                    # built by this forward pass reaches back only through the mask.
                    data_pert.x = mask * data.x + (1.0 - mask) * data.x[perm]
                    # The target is the TRUE label, not the model's own output. Targeting its own
                    # prediction creates a feedback loop - a bad mask degrades the prediction, which
                    # degrades the target, which degrades the mask - and that loop is what tore the
                    # subgraph run apart. A fixed target cannot drift.
                    # The model's own configured prediction loss, not a hardcoded MSE. For
                    # regression these are the same thing, but for classification graph_output is
                    # logits and out_true is one-hot, where an MSE would be measuring the wrong
                    # quantity entirely.
                    losses.append(self.loss_pred(
                        self(data_pert)['graph_output'], out_true
                    ).mean())
                loss_rdt = torch.stack(losses).mean()
            finally:
                if self.rdt_mask_only:
                    for p in params:
                        p.requires_grad_(True)

        self.log(
            'loss_rdt', loss_rdt.detach().cpu(),
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        self.log(
            'loss_pred', loss_pred.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        
        # ~ explanaition co-training
        # The explanation co-training procedure will try to approximately solve the prediction task that is 
        # given to the network purely through a sub-graph identification based on each individual channel's 
        # explanation masks. So this procedure will promote the explanation masks to form in such a way that 
        # they by themselves will already be maximally informative towards solving the main prediction problem 
        # without taking the actual features into account.
        
        loss_expl = torch.tensor(0.0, device=data.y.device)
        if self.importance_factor != 0:
            # The "training_explanation" method will calculate the loss for the explanation co-training
            # procedure.
            loss_expl = self.training_explanation(
                data=data,
                info=info,
                batch_size=batch_size,
            )

        self.log(
            'loss_expl', loss_expl.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        
        # ~ explanation regularization
        
        # Here we regularize the explanation masks to be more sparse by penalizing the L1 norm of those 
        # explanation masks, which will lead those node/edge values to become closer to 0, which are not 
        # absolutely needed to maintain either the prediction or the explanation performance.
        
        # loss_spar = (
        #     torch.mean(torch.abs(info['node_importance'])) +
        #     torch.mean(torch.abs(info['edge_importance']))
        # )
        
        # loss_spar = -(
        #     #torch.mean(torch.log(info['edge_importance'] + 1e-8))
        #     torch.mean(torch.log(1 - info['edge_importance'] + 1e-9)) +
        #     torch.mean(torch.log(1 - info['node_importance'] + 1e-9))
        # )
        
        loss_spar = torch.tensor(0.0, device=data.y.device)
        if self.sparsity_factor != 0:
            #loss_spar = (info['node_importance_norm'] - 0.5).pow(2).mean()
            ni = info['node_importance_norm']
            ei = info['edge_importance_norm']
            #loss_spar = torch.mean(torch.abs(ni))
            #loss_spar = (ni.abs() + 1e-8).pow(0.5).mean()
            loss_spar = hoyer_square_reg(ni)

        # ~ spread penalty
        # The mass terms above cannot see the difference between 1.0 on four nodes and 0.5 on
        # eight - both carry the same total - so on their own they do nothing about a mask that
        # locates the right region and then smears across its neighbourhood. This term charges for
        # the effective size of the mask's support instead of for its mass.
        #
        #   n_eff = (sum |x|)^2 / sum x^2
        #
        # which is exactly m for m nodes sharing the mass equally and 1 for all the mass on a single
        # node. Dividing by the node count makes it comparable across graph sizes.
        loss_spread = torch.tensor(0.0, device=data.y.device)
        if self.spread_factor != 0:
            ni = info['node_importance_norm']
            num_graphs = int(data.batch.max().item()) + 1
            counts = scatter(
                torch.ones_like(ni[:, :1]), data.batch, dim=0,
                reduce='sum', dim_size=num_graphs,
            ).clamp(min=1.0)
            l1 = scatter(ni.abs(), data.batch, dim=0, reduce='sum', dim_size=num_graphs)
            l2_sq = scatter(ni.pow(2), data.batch, dim=0, reduce='sum', dim_size=num_graphs)
            n_eff = l1.pow(2) / (l2_sq + 1e-8)
            # Only channels that actually carry a mask are asked to concentrate. Without this gate
            # a channel that is correctly silent - no motif of its sign present - would be pushed to
            # concentrate its residual noise onto one node, which is the opposite of the intent.
            alive = (l1 > 0.5).float()
            loss_spread = (n_eff / counts * alive).sum() / (alive.sum() + 1e-8)

        self.log(
            'loss_spread', loss_spread.detach().cpu(),
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        self.log(
            'loss_spar', loss_spar.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        
        # ~ contrastive loss
        # The contrastive loss is applied to improve the *representation learning*. More specifically we 
        # want to learn semantic representations of the explained subgraphs. So in each channel's graph 
        # embedding space we want to promote that similiarly structured sub-graph explanations are 
        # grouped together in clusters.
        
        loss_cont = torch.tensor(0.0)
        if self.contrastive_factor != 0:
            try:
                loss_cont = self.training_representation(
                    data=data,
                    info=info,
                    batch_size=batch_size,
                )
            except RuntimeError as exc:
                print(f'Contrastive Error: {exc}')
                loss_cont = torch.tensor(0.0)
        
        self.log(
            'loss_cont', loss_cont.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )
        
        # ~ uniformity loss
        # Encourages the graph embeddings to be uniformly distributed on the unit hypersphere
        # (per channel, independently). This prevents the embeddings from collapsing to a narrow
        # cone, which would make downstream clustering (e.g. HDBSCAN with cosine distance)
        # unable to distinguish meaningful sub-clusters.
        #
        # Uses a queue of past graph embeddings (analogous to MoCo's negative queue) so that the
        # uniformity is measured over thousands of embeddings, not just the current batch.
        #
        # Reference: Wang & Isola, "Understanding Contrastive Representation Learning through
        # Alignment and Uniformity on the Hypersphere" (ICML 2020).

        loss_unif = torch.tensor(0.0, device=data.y.device)
        if self.uniformity_factor != 0:
            graph_emb = info['graph_embedding']  # (B, D, K)
            for k in range(self.num_channels):
                z = F.normalize(graph_emb[:, :, k], dim=-1)  # (B, D)

                # Combine current batch with the uniformity queue for a larger sample
                unif_queue_k = getattr(self, f'unif_queue_{k}')  # (D, queue_size)
                z_all = torch.cat([z, unif_queue_k.T], dim=0)    # (B + queue_size, D)

                # Pairwise squared L2 distances between current batch and all embeddings
                # We only need batch-vs-all, not all-vs-all (saves memory, batch provides gradients)
                sq_dists = 2.0 - 2.0 * torch.mm(z, z_all.t())   # (B, B + queue_size)
                loss_unif_k = torch.log(torch.exp(-self.uniformity_t * sq_dists).mean() + 1e-8)
                loss_unif = loss_unif + loss_unif_k / self.num_channels

                # Enqueue current batch embeddings (no grad, like MoCo)
                self._dequeue_and_enqueue_unif(z.detach(), channel_idx=k)

        self.log(
            'loss_unif', loss_unif.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        # ~ fidelity loss

        loss_fid = torch.tensor(0.0, device=data.y.device)
        if self.fidelity_factor != 0:
            loss_fid = self.training_fidelity(
                data=data,
                info=info,
                batch_size=batch_size,
            )

        self.log(
            'loss_fid', loss_fid.detach().cpu(),
            prog_bar=True,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        # ~ subset fidelity loss
        # The fidelity test applied to random parts of a channel instead of the whole channel. See
        # the fidelity_subset_factor attribute.
        loss_fid_subset = torch.tensor(0.0, device=data.y.device)
        if self.fidelity_subset_factor != 0:
            loss_fid_subset = self.training_fidelity_subset(data=data, info=info)

        self.log(
            'loss_fid_subset', loss_fid_subset.detach().cpu(),
            prog_bar=False,
            on_epoch=True,
            on_step=False,
            batch_size=batch_size,
        )

        # ~ adding the various loss terms
        # In this section we are simply accumulating the overall loss term as a combination of all the individual loss
        # terms that were previously constructed.

        loss = (
            # loss from the primary output predictions
            self.prediction_factor * loss_pred
            # loss from the explanation co-training approximation
            + self.importance_factor * loss_expl
            # loss to encourage sparsity of explanations (optionally annealed upward)
            + self.sparsity_factor * loss_spar
            # loss to encourage the mask's mass to sit on few nodes rather than be smeared
            + self.spread_factor * loss_spread
            # loss requiring the prediction to survive randomising everything outside the
            # explanation (annealed)
            + rdt_weight * loss_rdt
            # loss pushing raw attention toward 0 or 1, so the reported mask has a stable scale
            + self.polar_factor * loss_polar
            # contrastive loss to encourage the formation of semantic embeddings
            + self.contrastive_factor * loss_cont
            # uniformity loss to spread embeddings on the hypersphere
            + self.uniformity_factor * loss_unif
            # fidelity loss to encourage positive fidelity values
            + self.fidelity_factor * loss_fid
            # fidelity of random parts of a channel, so that no part pulls against its channel
            + self.fidelity_subset_factor * loss_fid_subset
        )

        # Populate batch_metrics for external callbacks (detach + cpu to avoid GPU memory leaks)
        self.batch_metrics = {
            'loss': loss.detach().cpu(),
            'loss_pred': loss_pred.detach().cpu(),
            'loss_expl': loss_expl.detach().cpu(),
            'loss_spar': loss_spar.detach().cpu(),
            'loss_cont': loss_cont.detach().cpu(),
            'loss_unif': loss_unif.detach().cpu(),
            'loss_fid': loss_fid.detach().cpu(),
            # ~ explanation-loss redesign
            # Without these the training grid cannot show the terms that actually shape the mask,
            # which is how two separate failures this session went unnoticed for whole runs.
            'loss_rdt': loss_rdt.detach().cpu(),
            'loss_polar': loss_polar.detach().cpu(),
            'loss_spread': loss_spread.detach().cpu(),
        }
        if self._last_margin_met is not None:
            self.batch_metrics['margin_met'] = self._last_margin_met.cpu()

        return loss

    def to(self, device, *args, **kwargs):
        """
        Custom implementation to push the model to a specific ``device``.
        
        The custom overwrite is necessary to also push the running mean in the case of a regression model to the 
        new device. This running mean is an additional torch paramater which is not part of the model's default 
        parameters and therefore would not be pushed to the new device by the default ``to`` method.
        
        :param device: The device to which the model should be pushed.
        
        :returns: The model instance itself, now on the new device
        """
        if self.prediction_mode == 'regression':
            self.n_samples = self.n_samples.to(device)
            self.running_mean = self.running_mean.to(device)
            
        return super().to(device, *args, **kwargs)
    
    def training_prediction(self,
                            data: Data,
                            info: dict,
                            batch_size: int
                            ) -> float:
        """
        Given the input ``data`` instance, the corresponding model ``info`` dictionary returned by the model's forward method 
        and the integer ``batch_size``, this method will calculate and return the prediction loss of the model.
        
        :param data: The input PyG Data instance.
        :param info: The dictionary containing all the output values produced by the model's forward method.
        :param batch_size: The number of graph elements contained in the given ``data`` instance.
        
        :returns: A torch Tensor of shape (1, ) containing the aggregated prediction loss for the given ``data`` instance.
        """
        
        # out_pred: (B, O)
        out_pred = info['graph_output']
        
        # out_pred: (B, O)
        out_true = self._targets(data)
        
        # In the classification case the model outputs the classification LOGITS and it has to 
        # stay like that, but for the loss calculation we need the class proabilities which is 
        # why we apply the softmax function here.
        if self.prediction_mode == 'classification':
            
            # 17.04.24
            # If the label smoothing parameter is set, we will apply the label smoothing to the
            # target values. This will make the target values more robust against overfitting and
            # will promote the model to learn more generalizable features.
            # The idea is to use soft targets instead of the hard one-hot target vectors.
            # so a target of [1, 0] for example would become [0.9, 0.1] for a label smoothing.
            if self.label_smoothing:
                out_true = (1 - self.label_smoothing) * out_true + self.label_smoothing / self.target_dim
                
        if self.prediction_mode == 'bce':
            
            if self.label_smoothing:
                out_true = (1 - self.label_smoothing) * out_true + self.label_smoothing
        
        loss_pred = self.loss_pred(out_pred, out_true)
        loss_pred = loss_pred.mean()
        return loss_pred

    @torch.no_grad()
    def _momentum_update(self):
        """Update momentum projection layers via exponential moving average."""
        m = self.contrastive_momentum
        for param, param_m in zip(self.projection_layers.parameters(),
                                  self.projection_layers_momentum.parameters()):
            param_m.data = m * param_m.data + (1.0 - m) * param.data

        for param, param_m in zip(self.channel_projection_layers.parameters(),
                                  self.channel_projection_layers_momentum.parameters()):
            param_m.data = m * param_m.data + (1.0 - m) * param.data

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor, channel_idx: int):
        """
        Insert a batch of L2-normalized key embeddings into the queue for the given channel.

        :param keys: (B, D) tensor of L2-normalized embeddings
        :param channel_idx: which channel's queue to update
        """
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr[channel_idx])
        queue = getattr(self, f'queue_{channel_idx}')

        # If batch_size exceeds remaining space, wrap around
        if ptr + batch_size <= self.contrastive_queue_size:
            queue[:, ptr:ptr + batch_size] = keys.T
        else:
            remaining = self.contrastive_queue_size - ptr
            queue[:, ptr:] = keys[:remaining].T
            queue[:, :batch_size - remaining] = keys[remaining:].T

        self.queue_ptr[channel_idx] = (ptr + batch_size) % self.contrastive_queue_size

    @torch.no_grad()
    def _dequeue_and_enqueue_unif(self, embeddings: torch.Tensor, channel_idx: int):
        """
        Insert a batch of L2-normalized graph embeddings into the uniformity queue.

        :param embeddings: (B, D) tensor of L2-normalized graph embeddings
        :param channel_idx: which channel's uniformity queue to update
        """
        batch_size = embeddings.shape[0]
        ptr = int(self.unif_queue_ptr[channel_idx])
        queue = getattr(self, f'unif_queue_{channel_idx}')
        queue_size = queue.shape[1]

        if ptr + batch_size <= queue_size:
            queue[:, ptr:ptr + batch_size] = embeddings.T
        else:
            remaining = queue_size - ptr
            queue[:, ptr:] = embeddings[:remaining].T
            queue[:, :batch_size - remaining] = embeddings[remaining:].T

        self.unif_queue_ptr[channel_idx] = (ptr + batch_size) % queue_size

    def training_representation(self,
                                data: Data,
                                info: dict,
                                batch_size: int
                                ) -> float:
        """
        Implements MoCo-style contrastive learning for explanation representation learning.

        Uses a momentum-updated projection head and a queue of negative embeddings to decouple
        the number of negatives from the batch size. This produces a proper metric space where
        distance-based clustering of explanation embeddings is meaningful.

        The augmentation strategy creates a single augmented view per sample by:
        1. Adding strong noise to non-explained regions (preserving explanation structure)
        2. Adding gentle noise to explained regions (learning invariance)
        3. Randomly dropping edges in non-explained regions (structural augmentation)

        :returns: a single loss value in a torch.Tensor
        """
        loss_cont = torch.tensor(0.0, device=data.x.device)

        # ~ importance masks for augmentation
        # Optionally detach importance masks so the contrastive loss doesn't interfere
        # with explanation training (especially important early in training when explanations
        # are still noisy).
        node_importance_norm = info['node_importance_norm']
        edge_importance_norm = info['edge_importance_norm']

        if self.contrastive_detach_importance:
            node_importance_norm = node_importance_norm.detach()
            edge_importance_norm = edge_importance_norm.detach()

        # ~ adaptive binarization threshold
        # Instead of a fixed 0.7 threshold, use per-graph top-30% percentile of importance
        # values, with a minimum of 0.5 to avoid including too much noise.
        # percentile_values: (B, K)
        percentile_values = scatter(
            node_importance_norm, data.batch, dim=0, reduce='mean'
        ) + 0.5 * scatter(
            node_importance_norm, data.batch, dim=0, reduce='max'
        )
        # Use a blend of mean + 0.5*max as an adaptive threshold, clamped to [0.3, 0.8]
        percentile_values = torch.clamp(percentile_values * 0.5, min=0.3, max=0.8)
        # Expand back to per-node: (B*V, K)
        node_thresholds = percentile_values[data.batch]

        node_importance_bin = (node_importance_norm > node_thresholds).float()
        edge_importance_bin = (edge_importance_norm > 0.5).float()

        # ~ data augmentation (single augmented view)
        num_edges_attr = data.edge_attr.size(0)
        num_edges_idx = data.edge_index.size(1)
        num_edges_imp = edge_importance_bin.size(0)

        # edge_importance comes from edge_index (via attention), but edge_attr may have
        # a different count in some datasets. Pad or truncate the edge mask to match edge_attr.
        if num_edges_imp != num_edges_attr:
            if num_edges_imp < num_edges_attr:
                # Pad with zeros (non-explained)
                pad = torch.zeros(num_edges_attr - num_edges_imp, edge_importance_bin.size(1),
                                  device=self.device)
                edge_importance_bin = torch.cat([edge_importance_bin, pad], dim=0)
            else:
                # Truncate
                edge_importance_bin = edge_importance_bin[:num_edges_attr]

        # 1. Strong noise on non-explained regions, gentle noise on explained regions
        node_mask = torch.amax(node_importance_bin, dim=-1).unsqueeze(-1)  # (B*V, 1)
        edge_mask = torch.amax(edge_importance_bin, dim=-1).unsqueeze(-1)  # (num_edges_attr, 1)

        # Noise tensors match data dimensions exactly
        node_noise_strong = torch_gauss(list(data.x.size()), mean=0, std=self.contrastive_noise).to(self.device)
        edge_noise_strong = torch_gauss(list(data.edge_attr.size()), mean=0, std=self.contrastive_noise).to(self.device)
        node_noise_gentle = torch_gauss(list(data.x.size()), mean=0, std=self.contrastive_noise * 0.25).to(self.device)
        edge_noise_gentle = torch_gauss(list(data.edge_attr.size()), mean=0, std=self.contrastive_noise * 0.25).to(self.device)

        data_aug = data.clone()
        data_aug.x = data.x + node_mask * node_noise_gentle + (1 - node_mask) * node_noise_strong
        data_aug.edge_attr = data.edge_attr + edge_mask * edge_noise_gentle + (1 - edge_mask) * edge_noise_strong

        # 2. Structural augmentation: randomly drop edges in non-explained regions
        edge_drop_prob = 0.15
        edge_keep_mask = (torch.rand(num_edges_attr, device=self.device) > edge_drop_prob).float()
        edge_explained = torch.amax(edge_importance_bin, dim=-1)  # (num_edges_attr,)
        edge_keep_mask = torch.max(edge_keep_mask, edge_explained)
        data_aug.edge_attr = data_aug.edge_attr * edge_keep_mask.unsqueeze(-1)

        # Forward pass on augmented data
        info_aug = self(data_aug, stop_importance_grad=True)

        # ~ MoCo contrastive loss per channel
        # Update momentum encoder
        self._momentum_update()

        for k in range(self.num_channels):
            # Query: online projection of original graph embedding
            q = F.normalize(
                self.projection_layers[k](info['graph_embedding'][:, :, k]),
                dim=-1,
            )

            # Key: momentum projection of augmented graph embedding (no gradient)
            with torch.no_grad():
                # Apply momentum channel projection to augmented embeddings
                aug_embedding_k = info_aug['graph_embedding'][:, :, k]
                key = F.normalize(
                    self.projection_layers_momentum[k](aug_embedding_k),
                    dim=-1,
                )

            # Positive logits: (B, 1)
            l_pos = (q * key).sum(dim=-1, keepdim=True)

            # Negative logits from queue: (B, queue_size)
            queue_k = getattr(self, f'queue_{k}')
            l_neg = torch.mm(q, queue_k.clone().detach())

            # InfoNCE loss
            logits = torch.cat([l_pos, l_neg], dim=1) / self.contrastive_temp
            labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
            loss_k = F.cross_entropy(logits, labels)

            loss_cont = loss_cont + (1.0 / self.num_channels) * loss_k

            # Enqueue current keys
            self._dequeue_and_enqueue(key, channel_idx=k)

        # Log mean positive and negative similarity for monitoring
        with torch.no_grad():
            self.log('sim_pos', l_pos.mean().detach().cpu(),
                     prog_bar=True, on_epoch=True, on_step=False, batch_size=batch_size)
            self.log('sim_neg', l_neg.mean().detach().cpu(),
                     prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)

        return loss_cont
    
    def class_probabilities(self, output: torch.Tensor) -> torch.Tensor:
        """
        The class probabilities the model predicts from its raw classification ``output`` of shape
        (B, C), in the sense of its own prediction loss: the mean of the Dirichlet distribution for
        the evidential loss (alpha = softplus(output) + 1), independent sigmoids for 'bce', and a
        softmax otherwise.

        :param output: The raw output of the final layer.

        :returns: A tensor of shape (B, C).
        """
        if isinstance(self.loss_pred, EvidentialLoss):
            alpha = F.softplus(output) + 1.0
            return alpha / alpha.sum(dim=-1, keepdim=True)
        if self.prediction_mode == 'bce':
            return torch.sigmoid(output)
        return torch.softmax(output, dim=-1)

    def training_fidelity_subset(self,
                                 data: Data,
                                 info: dict,
                                 ) -> torch.Tensor:
        """
        Subset fidelity loss, see the ``fidelity_subset_factor`` attribute.

        For every graph of the batch one channel is drawn at random and a random subset of the
        graph's nodes (each with probability ``fidelity_subset_fraction``, at least one) is switched
        off in that channel's pooling through ``node_mask``. With f the output of the unchanged
        forward pass and f_part the output with the subset switched off, the fidelity of the part is

        - regression (channel 0 negative, channel 1 positive): f - f_part for the positive channel
          and f_part - f for the negative one,
        - classification (one channel per class): the fall of the predicted probability of the
          channel's class (``class_probabilities``), so that the test is about what the prediction
          uses and cannot be met in a range of the raw outputs that the prediction ignores.

        It is positive when the removed part was acting in its channel's direction. The loss is the
        mean of relu(-fidelity) over the graphs.

        :param data: The batch of the current training step.
        :param info: The result of the forward pass on that batch.

        :returns: The scalar loss.
        """
        regression = self.prediction_mode == 'regression'
        assert not regression or self.num_channels == 2, (
            'for regression the subset fidelity term needs a negative and a positive channel'
        )
        num_nodes = data.x.shape[0]
        num_graphs = int(data.batch.max().item()) + 1
        device = data.x.device

        # the subset: every node with probability fidelity_subset_fraction, plus one node per graph
        draw = torch.rand(num_nodes, device=device)
        lowest = scatter(draw, data.batch, dim=0, reduce='min', dim_size=num_graphs)
        selected = (draw < self.fidelity_subset_fraction) | (draw <= lowest[data.batch])
        # the channel in which the subset of a graph is switched off
        channel = torch.randint(0, self.num_channels, (num_graphs, ), device=device)

        mask_out = torch.ones_like(info['node_importance'], dtype=torch.float32)
        mask_out[selected, channel[data.batch][selected]] = 0.0

        out_part = self.forward(data, node_mask=mask_out)['graph_output']
        if regression:
            # deviation: (B, ) - how much the removed part contributed to the prediction
            deviation = (info['graph_output'] - out_part).view(num_graphs, -1)[:, 0]
            fidelity = torch.where(channel == 1, deviation, -deviation)
        else:
            assert out_part.shape[-1] == self.num_channels, (
                'for classification the subset fidelity term needs one channel per class'
            )
            # deviation: (B, C) - how much the removed part contributed to each class probability
            deviation = (
                self.class_probabilities(info['graph_output']) - self.class_probabilities(out_part)
            ).view(num_graphs, -1)
            fidelity = deviation.gather(1, channel.view(-1, 1)).squeeze(1)

        return torch.mean(F.relu(-fidelity))

    def training_fidelity(self,
                          data: Data,
                          info: dict,
                          batch_size: int,
                          ) -> float:
        """
        This method implements the fidelity training step. Based on the current Data instance ``data`` and the 
        ``info`` dictionary that was generated by the forward pass of the model. This method will calculate the 
        fidelity based loss and return it as a float value.
        
        The fidelity loss defines a loss values that promotes each channel's associated fidelity value to be 
        generally positive. A positive fidelity value indicates that a channel's explanation actually affects the 
        final prediction outcome in the same manner as the channel's intended interpretation. For example, for the 
        "positive" explanation channel, it should also actually have a positive contribution towards the predicted 
        regression value.
    
        This is done by running an additional forward pass for each channel where that channel's explanation is 
        masked from the prediction by setting all the attention values to zero. These modified forward results 
        are used to calculate the leave-one-out deviation difference regarding the original model output. 
        Depending on the task (regression or classification) the fidelity value is then calculated from those 
        deviation values and a loss is defined to promote positive fidelity values.
        
        :param data: The original torch Data instance with the input data for the model 
        :param info: The dict structure containing the model output for the original forward pass
        :param batch_size: The integer number of elements in the current batch.
        
        :returns: The float fidelity value
        """
        
        # Here we construct the leave-one-out deviation matrix. Essentially for every explanation channel 
        # of the model we mask out that explanation channel by setting all of its attention values to zero
        # and then do another forward pass with this modified input. The deviation between the original 
        # prediction and that modified prediction gives us an indication of how much that explanation channel 
        # contributes to the overall prediction. Specifically we can determine that effect for each of the 
        # output values (in the case of classification there will be multiple outputs).
        # We do this in the face of the thing.
        deviations = []
        for k in range(self.num_channels):
            mask_out = torch.ones_like(info['node_importance'], dtype=torch.float32)
            mask_out[:, k] = 0.0
            
            info_out = self.forward(
                data,
                node_mask=mask_out,
            )    
            deviations.append(info['graph_output'] - info_out['graph_output'])
            
        # deviations: (B, C, K)
        deviations = torch.stack(deviations, dim=-1)
            
        # fidelity: (B, K)
        # Unlike the raw deviations, which is a matrix for the outputs and the channels, the fidelity is a single 
        # value that is associated with each channel. The larger each channel's fidelity value, the higher the 
        # contribution of that channel towards the outcome of the prediction.
        # Most importantly, the fidelity is supposed to be a positive value. A positive fidelity value indicates
        # that the explanation highlighted by a channel actually acts in the same direction as that channel's
        # pre-determined interpretation.
        
        # For regression problems the fidelity is simple since the positive channel's contribution is already a 
        # positive values. Consequently we only need to invert the negative channels (channel 0) value to 
        # promote that to be canonically negative.
        if self.prediction_mode == 'regression':
            fidelity = deviations.squeeze()
            fidelity[:, 0] *= -1.0
            
        # For classification the fidelity is mainly defined through the diagonal elements of the deviation matrix.
        # Each channel corresponds to one output class. Therefore, each channel should positively influence it's 
        # corresponding class. The explanation depicted in that channel should generally increase the class logits
        # while decreasing (off-diagonal) all the other logits.
        elif self.prediction_mode == 'classification' or self.prediction_mode == 'bce':
            # diagonal
            fidelity = torch.diagonal(deviations, dim1=-2, dim2=-1) 
            # off-diagonal
            fidelity -= torch.sum((1.0 - torch.eye(self.num_channels)).to(self.device).unsqueeze(0) * deviations, dim=-2)
    
        return torch.mean(F.relu(-fidelity)) + 0.1 * torch.mean(torch.square(fidelity))
    
    def training_explanation(self, 
                             data: Data,
                             info: dict,
                             batch_size: int
                             ) -> float:
        """
        This method implements the explanation co-training loss that guides the explanation masks to 
        develop according to the pre-defined interpretations of the explanation channels.
        Given the current ``data`` instance and the resulting ``info`` of the model forward pass, 
        this method will calculate the explanation loss.
        
        :returns: A torch Tensor with a single loss value
        """
        
        loss_expl = 0.0
        
        if self.importance_target == 'node':
            
            # -- node-level explanation approximation --
            
            # node_importance: (B * V, K)
            # for each *node* these are attention values in the range [0, 1]
            node_importance = info['node_importance']
            
            #max_values = torch_scatter.scatter_max(node_importance, data.batch, dim=0)[0]
            num_graphs = data.batch.max().item() + 1
            max_values = scatter(node_importance, data.batch, dim=0, reduce='max', dim_size=num_graphs)
            max_values = torch.amax(max_values, dim=-1, keepdim=True)
            max_values = torch.where(max_values < 0.01, torch.ones_like(max_values) * 1e9, max_values)
            #print(max_values.shape, edge_importance.shape)
            node_importance = node_importance / max_values[data.batch]
            
            # node_importance_norm: (B * V, K)
            # max_values = torch_scatter.scatter_max(node_importance, data.batch, dim=0)[0] + 1e-8
            # node_importance = node_importance / max_values[data.batch]
            
            # node_transformed: (B * V, K)
            node_transformed = F.sigmoid(self.lay_transform_2(self.lay_transform_1(data.x).relu())) + self.importance_offset
            node_transformed = self.importance_offset * torch.ones_like(node_transformed, device=self.device)
            node_transformed = node_transformed * node_importance

            pooled_importance = self.lay_pool_importance(node_transformed, data.batch)

        elif self.importance_target == 'edge':
        
            # -- edge-level explanation approximation --
            
            # edge_importance: (B * E, K)
            edge_importance = info['edge_importance']
            
            # edge_input: (B * E, M + 2N)
            edge_input = torch.cat([data.edge_attr, data.x[data.edge_index[0]], data.x[data.edge_index[1]]], dim=-1)
            
            #max_values = torch_scatter.scatter_max(edge_importance, data.batch[data.edge_index[0]], dim=0)[0]
            num_graphs = data.batch.max().item() + 1
            max_values = scatter(edge_importance, data.batch[data.edge_index[0]], dim=0, reduce='max', dim_size=num_graphs)
            max_values = torch.amax(max_values, dim=-1, keepdim=True)
            max_values = torch.where(max_values < 0.01, torch.ones_like(max_values) * 1e9, max_values)
            #print(max_values.shape, edge_importance.shape)
            edge_importance = edge_importance / max_values[data.batch[data.edge_index[0]]]
            
            #edge_importance = torch.where(edge_importance < 0.1, edge_importance * 0.01, edge_importance)
            
            # edge_transformed: (B * E, K)
            edge_transformed = F.sigmoid(self.lay_transform_2(self.lay_transform_1(edge_input).relu()) - 5) + self.importance_offset
            edge_transformed = torch.ones_like(edge_transformed, device=self.device) * self.importance_offset
            edge_transformed = edge_transformed * edge_importance

            pooled_importance = self.lay_pool_importance(edge_transformed, data.batch[data.edge_index[0]])
        
        # ~ constructing the approximation
        
        # out_pred: (B, O)
        out_pred = info['graph_output']
        # out_pred: (B, O)
        out_true = self._targets(data).view(out_pred.shape)
        
        if self.importance_mode == 'regression':
            
            # Here we actually deviate from the original MEGAN implementation a little bit. In the original 
            # the explanation co-training loss for regression tasks is again an MSE loss that tries to interpolate 
            # the exact ground truth value from the pooled mask. However, it turns out that casting this into a 
            # classification problem and using BCE loss works better (cleaner explanation masks).
            # So here we construct the "true" labels simply as a binary decision problem of samples being either 
            # "positive" or "negative".
            
            if self.regression_margin > 0:
                # With margin: exclude ambiguous samples near the mean from the loss
                regression_mean = self._regression_split_value(out_true)
                regression_std = out_true.std()
                regression_lo = regression_mean - self.regression_margin * regression_std
                regression_hi = regression_mean + self.regression_margin * regression_std

                values_true = torch.cat([
                    out_true <= regression_lo,
                    out_true > regression_hi,
                ], axis=1).float()

                # Mask: only samples clearly in one class contribute to the loss
                sample_mask = ((out_true <= regression_lo) | (out_true > regression_hi)).any(dim=1)
            else:
                # No margin: clean partition at the mean
                regression_mean = self._regression_split_value(out_true)
                # Also needed by the difference-margin objective, which scales its margin by the
                # target's spread and must not depend on whether a sample margin was configured.
                regression_std = out_true.std()

                values_true = torch.cat([
                    out_true <= regression_mean,
                    out_true > regression_mean,
                ], axis=1).float()

                sample_mask = None

            values_pred = torch.tanh(0.1 * pooled_importance)
            values_true = values_true * 0.9

            if self.explanation_objective == 'pooled_bce':

                if sample_mask is not None and sample_mask.any():
                    loss_expl += F.binary_cross_entropy(
                        values_pred[sample_mask], values_true[sample_mask]
                    )
                else:
                    loss_expl += F.binary_cross_entropy(values_pred, values_true)

            else:
                # ~ difference margin
                # The BCE above is a two-sided setpoint: it drives the on-channel's pooled mass to a
                # fixed constant and the off-channel's to zero. The constant is the same whether the
                # true explanation is three nodes or ten, and since the pooling is a sum, the whole
                # objective is invariant to spreading that mass over more nodes. It therefore says
                # how much to highlight and never where.
                #
                # This replaces only the on-channel half. The requirement becomes one-sided: the
                # on-channel must exceed the off-channel by a margin proportional to how far the
                # target sits from the mean. Once that holds the term is flat and stops pulling,
                # which is the point - it leaves the prediction and spread terms to decide where the
                # mass goes, in the null space of the discrimination objective.
                on_is_positive = (out_true > regression_mean).view(-1).float()
                # pooled_importance: (B, K) with channel 0 negative and channel 1 positive
                n_pos = pooled_importance[:, 1]
                n_neg = pooled_importance[:, 0]
                n_on = torch.where(on_is_positive > 0.5, n_pos, n_neg)
                n_off = torch.where(on_is_positive > 0.5, n_neg, n_pos)

                delta = n_on - n_off
                margin = self.difference_margin_scale * (
                    (out_true.view(-1) - regression_mean).abs() / (regression_std + 1e-8)
                )
                # softplus rather than relu so the term keeps a gradient as it approaches
                # satisfaction instead of switching off abruptly at the boundary.
                loss_diff = F.softplus(margin - delta)

                # The off-channel exclusivity term is deliberately kept in its original BCE form.
                # It is the only thing holding background at the floor, and every reformulation the
                # review looked at that weakened or replaced it collapsed.
                off_pred = torch.where(on_is_positive > 0.5, values_pred[:, 0], values_pred[:, 1])
                if self.regression_split is not None and sample_mask is not None and (~sample_mask).any():
                    # Fixed split with a dead band: a sample inside the band carries no evidence
                    # either way, so its on-channel is held at the floor as well.
                    on_pred = torch.where(on_is_positive > 0.5, values_pred[:, 1], values_pred[:, 0])
                    off_pred = torch.cat([off_pred, on_pred[~sample_mask]])
                loss_off = F.binary_cross_entropy(
                    off_pred, torch.zeros_like(off_pred)
                )

                margin_met = (delta >= margin).float().mean()
                self._last_margin_met = margin_met.detach()
                self.log('margin_met', margin_met,
                         prog_bar=False, on_epoch=True, on_step=False)

                if sample_mask is not None and sample_mask.any():
                    loss_expl += loss_diff[sample_mask].mean()
                else:
                    loss_expl += loss_diff.mean()
                loss_expl += self.off_channel_factor * loss_off

            values_pred_ = info['edge_importance']
            values_true_ = values_true[data.batch[data.edge_index[0]]]
            #loss_expl = asym_binary_cross_entropy(values_pred, values_true)
            #loss_expl += F.binary_cross_entropy(values_pred_, values_true_)

        elif self.importance_mode == 'classification':

            # The classification case is quite simple in that we want each channels pooled importances to predict
            # each possible class as a binary classification problem using a BCE loss instead of a multi-class
            # classification problem.

            # values_true: (B, K)
            values_true = out_true
            # values_pred: (B, K)
            #values_pred = torch.sigmoid(scaling * (pooled_importance - offset))
            values_pred = torch.tanh(0.1 * pooled_importance)
            values_true = values_true * 0.9

            if self.explanation_objective == 'pooled_bce':

                loss_expl = F.binary_cross_entropy(values_pred, values_true)

            else:
                # ~ difference margin, classification form
                # The same reasoning as the regression case: the BCE above is a two-sided setpoint
                # that drives each channel's pooled mass to a fixed constant, so it dictates how
                # much is highlighted and never where, and it can never be satisfied. Here the
                # requirement becomes one-sided - the channel of the TRUE class must exceed the
                # strongest competing channel by a margin - after which the term goes flat and
                # leaves the allocation to the other terms.
                #
                # One deliberate difference from the regression form. There the margin is scaled by
                # |y - mean| / std, because a target far from the mean is more emphatically a member
                # of its class and deserves a stronger requirement. A classification label carries
                # no such gradation: every example is equally a member of its class. So the margin
                # is a CONSTANT here. Scaling it by the model's own predicted confidence was
                # considered and rejected - that is self-referential, and the same feedback loop
                # (worse mask -> worse confidence -> weaker demand -> worse mask) is what tore the
                # subgraph-sufficiency run apart.
                # on_idx: (B,) index of the true class for each graph
                on_idx = out_true.argmax(dim=-1)
                n_on = pooled_importance.gather(1, on_idx.unsqueeze(-1)).squeeze(-1)
                # strongest competitor, i.e. the pooled mass of the best wrong channel
                competitors = pooled_importance.scatter(
                    1, on_idx.unsqueeze(-1), float('-inf')
                )
                n_off = competitors.max(dim=-1).values

                loss_diff = F.softplus(self.difference_margin_scale - (n_on - n_off))
                # Optional weight per true class, see difference_margin_class_weights: 0 removes
                # the demand for a class that has nothing to point at.
                if self.difference_margin_class_weights is not None:
                    class_weights = torch.as_tensor(
                        self.difference_margin_class_weights,
                        dtype=loss_diff.dtype, device=loss_diff.device,
                    )
                    loss_diff = loss_diff * class_weights[on_idx]

                # The off-channel exclusivity term is kept, as in the regression form. It is the
                # only thing holding background at the floor, and every reformulation that weakened
                # it collapsed.
                off_sel = (out_true < 0.5)
                if off_sel.any():
                    loss_off = F.binary_cross_entropy(
                        values_pred[off_sel], torch.zeros_like(values_pred[off_sel])
                    )
                else:
                    loss_off = torch.tensor(0.0, device=values_pred.device)

                # Fraction of graphs on which the margin is already met. Logged because this
                # constant does NOT transfer between datasets - the same value was satisfied on 6%
                # of graphs on rb_dual_motifs and 83% on aqsoldb - and the existing mutagenicity
                # checkpoint could not be loaded to calibrate it in advance. Watching this early in
                # a run says immediately whether the term is binding or inert.
                margin_met = ((n_on - n_off) >= self.difference_margin_scale).float().mean()
                self._last_margin_met = margin_met.detach()
                self.log('margin_met', margin_met,
                         prog_bar=False, on_epoch=True, on_step=False)

                loss_expl = loss_diff.mean() + self.off_channel_factor * loss_off
                        
        return loss_expl
    
    def _predict_approximate(self,
                                results: List[dict],
                                values_true: np.ndarray,
                                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Given a list of ``results`` and the corresponding list of ground truth ``labels``, this method 
        will compute the explanation approximation of this ground truth objective. Specifically, the 
        function will return a tuple (out_true, out_pred) where both are numpy arrays of the shape 
        (num_graphs, num_channels) which represent the true and predicted labels of binary classification 
        objectives respectively.
        
        For a regression task, the continuous ground truth values are converted into the binary labels 
        of whether a value falls into the "positive/negative" range around the median value. Classification 
        targets are kept as they are.
        
        The predicted values are the result of a tanh function applied to the pooled importance values 
        of the explanation channels belonging to the corresponding input graph.
        
        :param results: A list of result dicts as they are returned by the ``forward_graphs`` method.
        :param values_true: A numpy array of the ground truth labels
        
        :returns: A tuple of two numpy arrays (out_true, out_pred)
        """
        
        out_pred: List[float] = []
        for result in results:
            
            if self.importance_target == 'node':
                
                # -- node-level explanation approximation --
                # for each *node* these are attention values in the range [0, 1]
                node_importance = result['node_importance']
                
                max_value = max(np.max(node_importance), 1e-6)
                node_importance = node_importance / max_value
                node_importance *= self.importance_offset
                
                # pooled_importances: (num_channels, )
                pooled_importance = np.sum(node_importance, axis=0)

            elif self.importance_target == 'edge':

                # -- edge-level explanation approximation --
                # for each *edge* these are attention values in the range [0, 1]
                # edge_importance: (num_edges, num_channels)
                edge_importance = result['edge_importance']

                max_value = max(np.max(edge_importance), 1e-6)
                edge_importance = edge_importance / max_value
                edge_importance *= self.importance_offset

                # pooled_importances: (num_channels, )
                pooled_importance = np.sum(edge_importance, axis=0)

            # prediction: (num_channels, )
            pred = np.tanh(0.1 * pooled_importance)
            out_pred.append(pred)
            
        # out_pred: (num_graphs, num_channels)
        out_pred = np.stack(out_pred, axis=0)
    
        # out_true: (num_graphs, num_channels)
        out_true = values_true
        # With a global baseline the labels are the total values, but the explanation channels (and the loss
        # that trains them) refer to the residual.
        if len(results) > 0 and 'graph_baseline' in results[0]:
            out_true = out_true - np.stack([result['graph_baseline'] for result in results]).reshape(out_true.shape)
        
        if self.importance_mode == 'regression':
            
            # Here we actually deviate from the original MEGAN implementation a little bit. In the original 
            # the explanation co-training loss for regression tasks is again an MSE loss that tries to interpolate 
            # the exact ground truth value from the pooled mask. However, it turns out that casting this into a 
            # classification problem and using BCE loss works better (cleaner explanation masks).
            # So here we construct the "true" labels simply as a binary decision problem of samples being either 
            # "positive" or "negative".
            
            regression_mean = np.mean(out_true) if self.regression_split is None else float(self.regression_split)

            out_true = np.concatenate([
                out_true <= regression_mean,
                out_true > regression_mean,
            ],
            axis=1)
            
        return out_true, out_pred
    
    def configure_optimizers(self):
        """
        This method returns the optimizer to be used for the training of the model.
        
        :returns: A ``torch.optim.Optimizer`` instance
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        #optimizer = torch.optim.AdamW(self.parameters(), lr=1)

        config = {
            'optimizer': optimizer,
        }
        
        if self.lr_scheduler == 'cyclic':

            scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=self.learning_rate,
                max_lr=self.learning_rate * 20,
                step_size_up=10,
                cycle_momentum=False,
                mode='triangular2',
            )
            config['lr_scheduler'] = scheduler
    
        return config
    
    def export_onnx(self,
                    out_dir: str,
                    example_graphs: t.List[tv.GraphDict],
                    processing=None,
                    **kwargs,
                    ) -> t.Dict[str, str]:
        """
        Exports this model to ONNX, together with the metadata a non-Python consumer
        needs to feed it correctly.

        A thin convenience wrapper around
        :func:`graph_attention_student.torch.export.export_megan_onnx` - see there for
        the full parameter documentation. Requires the ``export`` extra
        (``pip install graph_attention_student[export]``).

        :param out_dir: directory to write the model and its metadata into.
        :param example_graphs: representative graph dicts, used to trace the model and
            to generate the verification fixtures.
        :param processing: the MoleculeProcessing used to build the training data. When
            given, the featurization contract is written out alongside the model.

        :returns: a dict of the written paths, keyed by role.
        """
        from graph_attention_student.torch.export import export_megan_onnx
        return export_megan_onnx(
            self, out_dir, example_graphs, processing=processing, **kwargs)

    def leave_one_out_deviations(self,
                                 graphs: t.List[tv.GraphDict],
                                 batch_size: int = 256,
                                 ) -> np.ndarray:
        """
        Given a list of graph dict representations ``graphs``, this method will construct the 
        leave one out deviation data structure that contains the fidelity values for each graph 
        in the list and each explanation channel individually.
        
        The array returned by this method has the shape (B, O, K) where B is the number of graphs, 
        O the output dimension of the network and K the number of explanations channels used 
        by the network. 
        
        :param graphs: A list of all graph dict representations of graphs for which to calculate 
            the deviations
        :param batch_size: The number of graphs to query the model with at the same time.
        
        :returns: numpy array of shape (B, O, K)
        """
        # BATCH SIZE.  This default used to be 10_000 -- larger than most test splits, so
        # the loop below ran exactly once over a single batch holding the entire input and
        # the "chunking" was chunking in name only.  It bites harder here than for a plain
        # forward pass because every batch is pushed through the network num_channels + 1
        # times, so the peak is multiplied.  A 10_000-graph test split (a 100k pool at
        # NUM_TEST=0.1) got the process SIGKILLed with no traceback.  The result array is
        # (B, O, K) either way, so a bounded batch changes nothing but the peak.
        result = np.zeros((len(graphs), self.out_dim, self.num_channels,))
        loader = self._loader_from_graphs(graphs, batch_size=batch_size)
        
        index = 0
        # In the first instance we need to iterate over all the batches that were consructed from the 
        # data loader. All data instances contain the iformation of batch_size graphs in the flattened 
        # form
        for data in loader:
            
            # This is the actual number of graphs in the current batch. Note that this will most likely 
            # be == batch_size, but does not have to be when there is a number < batch_size left over at 
            # the end!
            _batch_size = np.max(data.batch.numpy()) + 1
            
            # This is the baseline for the deviation computation. This is the unmodified prediction of 
            # the model.
            # out_pred: (_batch_size, O) numpy
            out_pred = self.forward(data)['graph_output'].detach().numpy()
            
            # Then the whole point is that we need to calculate the fidelity for each channel 
            # independently. So for each channel we mask out that channel and then compute the updated 
            # predictions with that mask. This difference is the leave_one_out deviation.
            for channel_index in range(self.num_channels):
                node_mask = torch.ones((data.x.shape[0], self.num_channels)).to(self.device)
                node_mask[:, channel_index] = 0.0
                
                # out_mod: (_batch_size, O) numpy
                out_mod = self.forward(data, node_mask=node_mask)['graph_output'].detach().numpy()
                
                for i in range(_batch_size):
                    result[index + i, :, channel_index] = out_pred[i, :] - out_mod[i, :]
            
            index += _batch_size
                    
        return result
    
    
    
class MeganEnsemble(AbstractGraphModel, UncertaintyEstimatorMixin):
    
    def __init__(self,
                 models: List[Megan],
                 combine_importances_strategy: str = 'mean',
                 **kwargs,
                 ):
        AbstractGraphModel.__init__(self)
        UncertaintyEstimatorMixin.__init__(self)
        
        # All the models in the ensemble must have the same prediction mode (regression / classification)
        # otherwise it doesn't make sense to form an ensemble.
        if any(getattr(model, 'baseline', None) is not None for model in models):
            raise NotImplementedError('a MeganEnsemble of models with a global baseline is not supported yet')

        prediction_modes = set([model.prediction_mode for model in models])
        assert len(prediction_modes) == 1, 'All models in the ensemble must have the same prediction mode!'
        self.prediction_mode = prediction_modes.pop()
        
        self.models = models
        self.combine_importances_strategy = combine_importances_strategy
        
        self.prediction_mode = models[0].prediction_mode
        self.out_dim = models[0].out_dim
        
        self.hparams.update({
            'combine_importances_strategy': combine_importances_strategy, 
        })
        
        self.module_list = nn.ModuleList(models)
        self.calibration_model: Optional[IsotonicRegression] = None
        self.stack_model: Optional[None] = None
        
    def forward(self, data: Data, *args, **kwargs) -> Dict[str, torch.Tensor]:
        
        # ~ ensemble prediction
        # The forward pass of the ensemble model is quite simple. We simply iterate over all the individual
        # models in the ensemble and collect their predictions. The final prediction of the ensemble is then
        # the mean of all the individual predictions.
        results_list: List[Dict[str, torch.Tensor]] = []
        for model in self.module_list:
            results = model.forward(data)
            results_list.append(results)
            
        graph_output_stack = torch.stack([result['graph_output'] for result in results_list], dim=-1)
        graph_output_mean = graph_output_stack.mean(dim=-1)
        graph_output_std = graph_output_stack.std(dim=-1)
        # The base version of the graph uncertainty estimation is simply the standard deviation over the 
        # individual predictions of the ensemble.
        graph_uncertainty = graph_output_std
        
        # ~ combined explanations
        # ``_combine_importances`` takes a list of importance tensors (can be node or edge based) and then 
        # combines them into a single tensor according to the strategy that has been determined in the constructor.
        # Returns a tuple of three values (combined tensor, mean tensor, std tensor).
        node_importance, _, node_importance_std = self._combine_importances(
            [result['node_importance'] for result in results_list],
            strategy=self.combine_importances_strategy,
        )
        edge_importance, _, edge_importance_std = self._combine_importances(
            [result['edge_importance'] for result in results_list],
            strategy=self.combine_importances_strategy,
        )
        
        result = {
            # First of all we need to add all the standard stuff to comply with the normal MEGAN interface. In the end, the 
            # ensemble model should be usable in the same way as an individual model.
            'graph_output': graph_output_mean,
            'node_importance': node_importance,
            'edge_importance': edge_importance,
            # Then we add the standard deviation over the output as the uncertainty estimate.
            'graph_uncertainty': graph_uncertainty,
            # And finally we can add the additional information about the standard deviation over the importance explanations 
            # as additional outputs as well for the optional case than one of the downstream applications can make 
            # use of those
            'graph_output_stack': graph_output_stack,
            'node_importance_std': node_importance_std,
            'edge_importance_std': edge_importance_std,
        }
        
        # ~ mve uncertainty
        # Optionally it is possible that each of the individual models acts as an mean variance estimator
        # and predicts the variance of the target value distribution directly itself. In this case we want 
        # to calculate the overall predicted uncertainty as the mean of the individual variance estimations 
        # and the ensmeble uncertainty.
        graph_variance_list = []
        if self.prediction_mode == 'regression':
            graph_variance_list = [
                result['graph_variance'] 
                for result, model in zip(results_list, self.module_list)
                if 'graph_variance' in result and model.mve_active
            ]
            if graph_variance_list:
                graph_variance_stack = torch.stack(graph_variance_list, dim=-1)
                graph_std_stack = torch.sqrt(graph_variance_stack)
                graph_std_mean = graph_std_stack.mean(dim=-1)
                graph_uncertainty = 0.5 * (graph_output_std + graph_std_mean)
                
                result['graph_uncertainty'] = graph_uncertainty
                result['graph_variance_stack'] = graph_variance_stack
                
        elif self.prediction_mode == 'classification':
            
            # ~ overall probabilities
            evidence_stack = F.relu(graph_output_stack)
            evidence_mean = torch.mean(evidence_stack, dim=-1)
            alphas = evidence_mean + 1
            S = torch.sum(alphas, dim=-1, keepdim=True)
            evidential_uncertainty = self.out_dim / S
            probas = (alphas / S) * (1 - evidential_uncertainty) + evidential_uncertainty / self.out_dim
            result['graph_probas'] = probas
            
            # ~ evidential uncertainty
            evidence_std = torch.std(evidence_stack, dim=-1)
            ensemble_uncertainty = torch.mean(evidence_std, dim=-1, keepdim=True)
            graph_uncertainty = 0.5 * (evidential_uncertainty + ensemble_uncertainty)
            result['graph_uncertainty'] = graph_uncertainty
            
        return result
        
    def forward_graphs(self, graphs: List[dict], **kwargs) -> List[dict]:
        results: List[Dict] = super().forward_graphs(graphs, **kwargs)

        # ~ uncertainty calibration
        # If the model has already been calibrated, we will apply the calibration to the raw uncertainty 
        # estimates.
        if self.is_uncertainty_calibrated():
            for result in results:
                result['graph_uncertainty'] = self.calibration_model.predict(result['graph_uncertainty'])
        
        # ~ model stacking
        # If model stacking has been applied to the ensemble, we will apply the stacked model (meta learner)
        # to the outputs of the individual models to obtain the overall ensemble prediction.
        if self.is_prediction_stacked():
            for result in results:
                result['graph_output'] = self.stack_model.predict(result['graph_output_stack'].reshape(1, -1))[0]
                #print(result['graph_output'])
                pass
        
        return results
        
    # ~ model stacking
    
    def stack_predictions(self,
                          graphs: List[tv.GraphDict],
                          values: np.ndarray,
                          ) -> None:
        
        # values: (num_graphs, num_outputs)
        
        results: List[dict] = self.forward_graphs(graphs)
        
        # graph_outputs: (num_graphs, num_outputs, num_models)
        graph_outputs = np.stack([result['graph_output_stack'] for result in results], axis=0)
        graph_outputs = graph_outputs.reshape(graph_outputs.shape[0], -1)
        
        if self.prediction_mode == 'regression':
            self.stack_model = LinearRegression()
            self.stack_model.fit(graph_outputs, values)
        
    def is_prediction_stacked(self) -> bool:
        return self.stack_model is not None
        
    # ~ uncertainty calibration
        
    def calibrate_uncertainty(self, 
                              graphs: List[tv.GraphDict],
                              errors: np.ndarray,
                              ) -> None:
        
        results: List[dict] = self.forward_graphs(graphs)
        
        uncertainty_pred = np.array([float(result['graph_uncertainty']) for result in results])
        uncertainty_true = np.array([float(value) for value in errors])
        
        self.calibration_model = IsotonicRegression(
            #y_min=np.min(uncertainty_true) - 1,
            #y_max=np.max(uncertainty_true) + 1,
            out_of_bounds='clip',
            #increasing='auto',
        )
        self.calibration_model.fit(uncertainty_pred, uncertainty_true)
    
    def is_uncertainty_calibrated(self) -> bool:
        return self.calibration_model is not None
        
    # ~ model saving and loading
    # Overwriting the default save and load functions to and from the disk.
    
    def save(self, path: str):
        
        os.mkdir(path)
        
        ensemble_path = os.path.join(path, 'ensemble.ckpt')
        torch.save({
            'num_models': len(self.models),
            'hyper_parameters': self.hparams,
            'pytorch-lightning_version': pl.__version__,
            # 31.08.24: Adding the version of the package to the saved model so that 
            #           during loading we can provide this information to the user in case 
            #           the loading process fails due to a version mismatch...
            'version': get_version(),
        }, ensemble_path)
        
        for i, model in enumerate(self.models):
            model_path = os.path.join(path, f'model_{i}.ckpt')
            model.save(model_path)
            
    @classmethod
    def load(cls, path: str):
        
        assert os.path.isdir(path), f'The given path needs to be a folder in order to load an ensemble!'
        
        ensemble_path = os.path.join(path, 'ensemble.ckpt')
        ensemble = torch.load(ensemble_path, weights_only=False)
        
        models: List[Megan] = []
        for i in range(ensemble['num_models']):
            model_path = os.path.join(path, f'model_{i}.ckpt')
            model = Megan.load(model_path)
            models.append(model)
        
        return cls(models=models, **ensemble['hyper_parameters'])
