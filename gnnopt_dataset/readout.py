import torch
import torch.nn as nn


class DielectricReadout(nn.Module):
    """
    Readout head for predicting the real or imaginary part of the dielectric function
    at 251 interpolated energy points (0-50 eV), matching the GNNOpt dataset.

    Attention pooling (unchanged from original):
        a_i  = softmax_i( SiLU( W_pool * h_i ) )   [N, d_node], softmax over nodes per graph
        h_G  = sum_i( a_i * h_i )                  [G, d_node]

    Output MLP:
        out  = mlp_out(h_G)                         [G, 251]

    No imag/real split — we only predict eps_real or eps_imag here.

    Args:
        d_node:     node feature dimension
        n_hidden:   hidden dim of output MLP
        depth:      number of hidden layers in output MLP
        n_out:      number of output points (251 for GNNOpt real dielectric)
        plain_last: if True, no activation on the final MLP layer
    """

    def __init__(
        self,
        d_node: int,
        n_hidden: int,
        depth: int = 2,
        n_out: int = 251,
        plain_last: bool = True,
    ):
        super().__init__()
        self.n_out = n_out

        # Attention pooling MLP
        self.pool_mlp = nn.Sequential(
            nn.Linear(d_node, d_node),
            nn.SiLU(),
        )

        # Output MLP: d_node -> [n_hidden]*depth -> n_out
        layers = []
        in_dim = d_node
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, n_hidden))
            layers.append(nn.SiLU())
            in_dim = n_hidden
        layers.append(nn.Linear(in_dim, n_out))
        if not plain_last:
            layers.append(nn.SiLU())
        self.mlp_out = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor, node_graph_index: torch.Tensor):
        """
        Args:
            h:                [N, d_node]  node features
            node_graph_index: [N]          graph index per node

        Returns:
            out:      [G, 251]   real dielectric at 251 energy points
            eps_imag: None       (not predicted in this setup)
            eps_real: [G, 251]   same as out
        """
        G = int(node_graph_index.max().item()) + 1
        N, d = h.shape

        # --- Attention pooling (identical to original) ---
        att = self.pool_mlp(h)                                              # [N, d_node]

        att_max = h.new_full((G, d), float('-inf'))
        att_max.index_reduce_(0, node_graph_index, att, reduce='amax', include_self=True)
        att_exp = torch.exp(att - att_max[node_graph_index])               # [N, d_node]
        att_sum = h.new_zeros(G, d).index_add(0, node_graph_index, att_exp)
        att_norm = att_exp / att_sum[node_graph_index].clamp(min=1e-12)    # [N, d_node]

        h_G = h.new_zeros(G, d).index_add(0, node_graph_index, h * att_norm)  # [G, d_node]

        # --- Output MLP ---
        out = self.mlp_out(h_G)   # [G, 251]

        return out