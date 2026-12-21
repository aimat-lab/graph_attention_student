"""
Select-then-predict variant of MEGAN ("design B" of the graph-transformer study).

The ordinary MEGAN encoder stays on as the *selector*: its gated message passing produces the
per-channel node masks exactly as before, and every explanation loss in ``Megan.training_step``
keeps acting on those masks. A small transformer per channel then acts as the *predictor*. It sees
every atom of a graph at once, but its attention is gated by the selector's mask on both the keys
and the values, with a null token that absorbs the attention when nothing is highlighted.

Two properties of the original model are meant to survive the all-to-all attention this way:

- Closure. Evidence can only enter the prediction through highlighted atoms, because an atom with
  mask ~0 contributes ~0 to every value it could be read through and is ~0 in the readout.
- A label-blind channel assignment. The channels are decided by the selector, whose gates only see
  what flows through open edges, so it cannot cheaply learn which side of the mean a graph is on.

This is a prototype. It is constructed directly by the ``experiments/pilot_megan_select_predict*``
experiments and is not wired into the main experiment pipeline or the checkpoint loading of ``Megan``.
"""
import math
import typing as t

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, to_dense_batch

from graph_attention_student.torch.megan import Megan


def random_walk_se(edge_index: torch.Tensor,
                   batch: torch.Tensor,
                   steps: int,
                   ) -> torch.Tensor:
    """
    Random-walk structural encodings (RWSE): for every node, the probability that a random walk
    started there is back after 1 ... ``steps`` steps. Computed densely per graph, which is cheap
    for molecule-sized graphs.

    :returns: tensor of shape (num_nodes, steps)
    """
    # adj: (B, N, N) with N the size of the largest graph in the batch
    adj = to_dense_adj(edge_index, batch=batch)
    trans = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    walk = trans
    returns = [torch.diagonal(walk, dim1=-2, dim2=-1)]
    for _ in range(steps - 1):
        walk = walk @ trans
        returns.append(torch.diagonal(walk, dim1=-2, dim2=-1))

    # rwse: (B, N, steps) -> (num_nodes, steps), keeping only the real (non-padding) nodes
    rwse = torch.stack(returns, dim=-1)
    _, real = to_dense_batch(batch.new_zeros((batch.size(0), 1), dtype=torch.float), batch)
    return rwse[real]


class GatedAttentionBlock(nn.Module):
    """
    Pre-norm transformer block whose attention is gated by a per-token mask ``gate`` in [0, 1].

    With ``gated=True`` three things happen, and all three are needed:

    - key bias: ``log(gate + eps)`` is added to every attention logit, so atoms with a low mask
      receive little attention;
    - value gate: values are multiplied by the gate, so an atom contributes at most its mask even
      when a strong raw score pulls attention towards it;
    - null token: a learned key with a zero value. Softmax renormalizes over whatever keys are
      left, so without it a channel whose masks are uniformly small would still read those atoms
      at full strength.

    With ``gated=False`` the block is a plain transformer block that reads every token.
    """

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 ff_mult: int = 2,
                 gated: bool = True,
                 eps: float = 1e-4,
                 ):
        super().__init__()
        assert dim % num_heads == 0, 'dim has to be divisible by num_heads'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.gated = gated
        self.eps = eps

        self.norm_attn = nn.LayerNorm(dim)
        self.lay_qkv = nn.Linear(dim, 3 * dim)
        self.lay_out = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.lay_ff = nn.Sequential(
            nn.Linear(dim, ff_mult * dim),
            nn.SiLU(),
            nn.Linear(ff_mult * dim, dim),
        )
        if self.gated:
            # null_key: (H, 1, d) - one learned key per head, its value is fixed to zero
            self.null_key = nn.Parameter(torch.zeros(num_heads, 1, self.head_dim))

    def forward(self,
                h: torch.Tensor,
                gate: torch.Tensor,
                real: torch.Tensor,
                ) -> torch.Tensor:
        """
        :param h: token states of shape (B, N, D)
        :param gate: mask values of shape (B, N), in [0, 1]
        :param real: boolean tensor of shape (B, N), False for padding tokens

        :returns: the updated token states of shape (B, N, D)
        """
        num_graphs, num_tokens, _ = h.shape

        # q, k, v: (B, H, N, d)
        q, k, v = self.lay_qkv(self.norm_attn(h)).chunk(3, dim=-1)
        q, k, v = (x.view(num_graphs, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
                   for x in (q, k, v))

        # scores: (B, H, N, N)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.gated:
            scores = scores + torch.log(gate + self.eps)[:, None, None, :]
            v = v * gate[:, None, :, None]
        scores = scores.masked_fill(~real[:, None, None, :], float('-inf'))

        if self.gated:
            # null_scores: (B, H, N, 1)
            null_scores = (q * self.null_key.unsqueeze(0)).sum(dim=-1, keepdim=True) / math.sqrt(self.head_dim)
            attn = torch.cat([null_scores, scores], dim=-1).softmax(dim=-1)
            # the null token's value is zero, so it only takes attention away
            out = attn[..., 1:] @ v
        else:
            out = scores.softmax(dim=-1) @ v

        out = out.transpose(1, 2).reshape(num_graphs, num_tokens, self.dim)
        h = h + self.lay_out(out)
        h = h + self.lay_ff(self.norm_ff(h))
        return h


class MeganSelectPredict(Megan):
    """
    MEGAN as a selector, plus one gated softmax transformer per explanation channel as the
    predictor. Accepts every ``Megan`` constructor argument, plus:

    :param predictor_dim: token width of the predictor transformers
    :param predictor_layers: number of attention blocks per channel
    :param predictor_heads: attention heads per block
    :param rwse_steps: random-walk steps of the structural encoding appended to every token
    :param predictor_gating: if False, the predictor is a plain transformer that reads every atom
        (no key bias, no value gate, no null token); only the readout stays mask-weighted. This is
        the ablation that removes closure while keeping the local selector.
    :param aux_factor: weight of an auxiliary prediction loss on the selector's own MEGAN head.
        With 0 the selector is trained only through the predictor and the explanation losses.

    The forward pass returns the usual ``Megan`` info dict. ``graph_output`` is the predictor's
    output; the selector's own head output is kept as ``graph_output_selector``.
    """

    def __init__(self,
                 *args,
                 predictor_dim: int = 64,
                 predictor_layers: int = 2,
                 predictor_heads: int = 4,
                 rwse_steps: int = 8,
                 predictor_gating: bool = True,
                 aux_factor: float = 0.0,
                 **kwargs,
                 ):
        super().__init__(*args, **kwargs)
        self.predictor_dim = predictor_dim
        self.predictor_layers = predictor_layers
        self.predictor_heads = predictor_heads
        self.rwse_steps = rwse_steps
        self.predictor_gating = predictor_gating
        self.aux_factor = aux_factor
        self.hparams.update({
            'predictor_dim': predictor_dim,
            'predictor_layers': predictor_layers,
            'predictor_heads': predictor_heads,
            'rwse_steps': rwse_steps,
            'predictor_gating': predictor_gating,
            'aux_factor': aux_factor,
        })

        # Every token is the selector's node embedding for that channel plus the atom's RWSE. The
        # selector embedding of a highlighted atom only contains what reached it through open
        # gates, so feeding it to the predictor keeps closure intact.
        token_dim = self.units[-1] + rwse_steps
        self.predictors = nn.ModuleList([
            nn.ModuleDict({
                'embed': nn.Linear(token_dim, predictor_dim),
                'blocks': nn.ModuleList([
                    GatedAttentionBlock(predictor_dim, predictor_heads, gated=predictor_gating)
                    for _ in range(predictor_layers)
                ]),
                'norm': nn.LayerNorm(predictor_dim),
            })
            for _ in range(self.num_channels)
        ])
        self.predictor_head = nn.Sequential(
            nn.Linear(self.num_channels * predictor_dim, predictor_dim),
            nn.SiLU(),
            nn.LayerNorm(predictor_dim),
            nn.Linear(predictor_dim, self.out_dim),
        )

    def forward(self, data: Data, *args, **kwargs) -> t.Dict[str, torch.Tensor]:
        # The selector pass is the unchanged MEGAN forward, including any ablation mask, so the
        # leave-one-out fidelity and RDT both act on the masks the predictor is gated with.
        info = super().forward(data, *args, **kwargs)
        info['graph_output_selector'] = info['graph_output']
        info['graph_output'] = self.predictor_pass(data, info)
        return info

    def predictor_pass(self,
                       data: Data,
                       info: dict,
                       swap_below: t.Optional[float] = None,
                       swap_part: str = 'all',
                       generator: t.Optional[torch.Generator] = None,
                       ) -> torch.Tensor:
        """
        The predictor half of the forward pass, on top of the selector's ``info``.

        With ``swap_below`` set this becomes the token-swap test of closure. In every channel, the
        predictor tokens of the atoms whose mask is below that value are permuted among themselves
        across the batch, so they come from other graphs, while the gates stay those of the
        original atoms. ``swap_part`` picks what is exchanged: 'all', 'embedding' (the selector
        embedding) or 'rwse' (the structural encoding). A closed predictor's output does not move.

        :returns: the graph output of shape (B, O)
        """
        # gates: (B * V, K) - the same normalized mask MEGAN's own readout uses
        gates = info['node_importance_norm']
        # node_embedding: (B * V, D, K)
        node_embedding = info['node_embedding']
        with torch.no_grad():
            rwse = random_walk_se(data.edge_index, data.batch, self.rwse_steps)

        pooled = []
        for k, predictor in enumerate(self.predictors):
            embedding, structure = node_embedding[:, :, k], rwse
            if swap_below is not None:
                outside = torch.where(gates[:, k] < swap_below)[0]
                source = outside[torch.randperm(len(outside), generator=generator).to(outside.device)]
                if swap_part in ('all', 'embedding'):
                    embedding = embedding.clone()
                    embedding[outside] = embedding[source]
                if swap_part in ('all', 'rwse'):
                    structure = structure.clone()
                    structure[outside] = structure[source]

            tokens = predictor['embed'](torch.cat([embedding, structure], dim=-1))
            # h: (B, N, P), real: (B, N), gate: (B, N)
            h, real = to_dense_batch(tokens, data.batch)
            gate, _ = to_dense_batch(gates[:, k], data.batch)
            for block in predictor['blocks']:
                h = block(h, gate, real)
            h = predictor['norm'](h)
            # Same readout bottleneck as MEGAN: a mask-weighted sum over the atoms.
            pooled.append((h * gate.unsqueeze(-1)).sum(dim=1))

        output = self.predictor_head(torch.cat(pooled, dim=-1))
        if self.prediction_mode == 'regression':
            output = output + self.regression_reference
        return output

    @torch.no_grad()
    def token_swap_outputs(self,
                           graphs: t.List[dict],
                           swap_below: float,
                           swap_part: str = 'all',
                           draws: int = 3,
                           seed: int = 0,
                           batch_size: int = 256,
                           ) -> np.ndarray:
        """
        Runs the token-swap test of ``predictor_pass`` on ``graphs``, ``draws`` times with
        independent permutations. The atoms are only exchanged within a batch, so ``batch_size``
        sets the pool they are drawn from.

        :returns: array of shape (draws, len(graphs), O) with the graph outputs
        """
        generator = torch.Generator().manual_seed(seed)
        result = []
        for _ in range(draws):
            outputs = []
            for data in self._loader_from_graphs(graphs, batch_size=batch_size):
                data = data.to(self.device)
                info = self.forward(data)
                output = self.predictor_pass(data, info, swap_below, swap_part, generator)
                outputs.append(output.cpu().numpy())
            result.append(np.concatenate(outputs, axis=0))
        return np.stack(result)

    def training_prediction(self, data: Data, info: dict, batch_size: int) -> torch.Tensor:
        loss = super().training_prediction(data, info, batch_size)
        if self.aux_factor > 0:
            info_selector = dict(info)
            info_selector['graph_output'] = info['graph_output_selector']
            loss = loss + self.aux_factor * super().training_prediction(data, info_selector, batch_size)
        return loss
