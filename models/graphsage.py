"""
models/graphsage.py
────────────────────
Heterogeneous GraphSAGE using PyG's HeteroConv.
"""

from __future__ import annotations
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv


class NodeEncoder(nn.Module):
    def __init__(self, in_channels_dict: Dict[str, int], hidden_channels: int):
        super().__init__()
        self.projections = nn.ModuleDict({
            ntype: nn.Sequential(
                nn.Linear(in_c, hidden_channels, bias=False),
                nn.LayerNorm(hidden_channels),
                nn.ReLU(),
            )
            for ntype, in_c in in_channels_dict.items()
            if in_c > 0
        })

    def forward(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            ntype: self.projections[ntype](x) if ntype in self.projections else x
            for ntype, x in x_dict.items()
        }


class HeteroGraphSAGE(nn.Module):
    """
    Parameters
    ----------
    in_channels_dict : {node_type: feature_dim}
    hidden_channels  : internal width (used for ALL SAGEConv layers)
    out_channels     : final embedding dimension
    num_layers       : number of message-passing layers
    dropout          : dropout probability
    metadata         : HeteroData.metadata() -> (node_types, edge_types)
    """

    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_channels:  int,
        out_channels:     int,
        num_layers:       int,
        dropout:          float,
        metadata: Tuple,
        aggregator:       str = "mean",
    ):
        super().__init__()
        _, edge_types = metadata

        self.encoder = NodeEncoder(in_channels_dict, hidden_channels)
        self._node_types = list(in_channels_dict.keys())
        self.dropout = dropout
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        # All intermediate layers use hidden_channels -> hidden_channels.
        # A final projection head maps hidden -> out.
        self.layers: nn.ModuleList = nn.ModuleList()
        self.norms:  nn.ModuleList = nn.ModuleList()

        for _ in range(num_layers):
            conv = HeteroConv(
                {et: SAGEConv(hidden_channels, hidden_channels, aggr=aggregator)
                 for et in edge_types},
                aggr="sum",
            )
            self.layers.append(conv)
            self.norms.append(nn.ModuleDict({
                ntype: nn.LayerNorm(hidden_channels) for ntype in self._node_types
            }))

        # Final projection to output dimension
        self.head = nn.ModuleDict({
            ntype: nn.Linear(hidden_channels, out_channels)
            for ntype in self._node_types
        })

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict,
    ) -> Dict[str, torch.Tensor]:
        # 1. Initial projection to hidden dimension
        h_dict = self.encoder(x_dict)

        # 2. Message passing layers with residual connections
        for i, (layer, norm_dict) in enumerate(zip(self.layers, self.norms)):
            # Store previous embeddings for the residual connection
            h_prev = h_dict

            # Get message-passed embeddings
            h_res = layer(h_prev, edge_index_dict)

            # Apply residual, normalization, and activation
            h_dict = {}
            for ntype in h_prev.keys():
                # Add residual connection (if messages were passed for this type)
                node_h = h_prev[ntype] + h_res.get(ntype, 0)
                # Apply normalization, activation, and dropout
                node_h = norm_dict[ntype](node_h)
                node_h = F.relu(node_h)
                node_h = F.dropout(node_h, p=self.dropout, training=self.training)
                h_dict[ntype] = node_h

        # 3. Final projection to output dimension and L2-normalization
        return {
            # ntype: F.normalize(self.head[ntype](h_n), p=2, dim=-1)
            ntype: self.head[ntype](h_n)
            for ntype, h_n in h_dict.items()
        }

    def decode(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        return (z_src * z_dst).sum(dim=-1)
        # Dim=-1 computes the cosine similarity feature-wise between the two node matrices
        # return torch.nn.functional.cosine_similarity(z_src, z_dst, dim=-1)
    




# """
# models/graphsage.py
# ────────────────────
# Heterogeneous GraphSAGE using PyG's HeteroConv.
# """

# from __future__ import annotations
# from typing import Dict, Tuple
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import SAGEConv, HeteroConv


# class NodeEncoder(nn.Module):
#     def __init__(self, in_channels_dict: Dict[str, int], hidden_channels: int):
#         super().__init__()
#         self.projections = nn.ModuleDict({
#             ntype: nn.Sequential(
#                 nn.Linear(in_c, hidden_channels, bias=True),
#                 nn.LayerNorm(hidden_channels),
#                 nn.ReLU(),
#             )
#             for ntype, in_c in in_channels_dict.items()
#             if in_c > 0
#         })

#     def forward(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
#         return {
#             ntype: self.projections[ntype](x) if ntype in self.projections else x
#             for ntype, x in x_dict.items()
#         }


# class HeteroGraphSAGE(nn.Module):
#     """
#     Parameters
#     ----------
#     in_channels_dict : {node_type: feature_dim}
#     hidden_channels  : internal width (used for ALL SAGEConv layers)
#     out_channels     : final embedding dimension
#     num_layers       : number of message-passing layers
#     dropout          : dropout probability
#     metadata         : HeteroData.metadata() -> (node_types, edge_types)
#     """

#     def __init__(
#         self,
#         in_channels_dict: Dict[str, int],
#         hidden_channels:  int,
#         out_channels:     int,
#         num_layers:       int,
#         dropout:          float,
#         metadata: Tuple,
#         aggregator:       str = "mean",
#     ):
#         super().__init__()
#         _, edge_types = metadata

#         self.encoder = NodeEncoder(in_channels_dict, hidden_channels)
#         self._node_types = list(in_channels_dict.keys())
#         self.dropout = dropout
#         self.num_layers = num_layers
#         self.hidden_channels = hidden_channels
#         self.out_channels = out_channels

#         # All intermediate layers use hidden_channels -> hidden_channels.
#         # A final projection head maps hidden -> out.
#         self.layers: nn.ModuleList = nn.ModuleList()
#         self.norms:  nn.ModuleList = nn.ModuleList()

#         for _ in range(num_layers):
#             conv = HeteroConv(
#                 {et: SAGEConv(hidden_channels, hidden_channels, aggr=aggregator)
#                  for et in edge_types},
#                 aggr="sum",
#             )
#             self.layers.append(conv)
#             self.norms.append(nn.ModuleDict({
#                 ntype: nn.LayerNorm(hidden_channels) for ntype in self._node_types
#             }))

#         # Final projection to output dimension
#         self.head = nn.ModuleDict({
#             ntype: nn.Linear(hidden_channels, out_channels)
#             for ntype in self._node_types
#         })

#     def forward(
#         self,
#         x_dict: Dict[str, torch.Tensor],
#         edge_index_dict: Dict,
#     ) -> Dict[str, torch.Tensor]:
#         # 1. Initial projection to hidden dimension
#         h_dict = self.encoder(x_dict)

#         # 2. Message passing layers with residual connections
#         for i, (layer, norm_dict) in enumerate(zip(self.layers, self.norms)):
#             # Store previous embeddings for the residual connection
#             h_prev = h_dict

#             # Get message-passed embeddings
#             h_res = layer(h_prev, edge_index_dict)

#             # Apply residual, normalization, and activation
#             h_dict = {}
#             for ntype in h_prev.keys():
#                 # Add residual connection (if messages were passed for this type)
#                 node_h = h_prev[ntype] + h_res.get(ntype, 0)
#                 # Apply normalization, activation, and dropout
#                 node_h = norm_dict[ntype](node_h)
#                 node_h = F.relu(node_h)
#                 node_h = F.dropout(node_h, p=self.dropout, training=self.training)
#                 h_dict[ntype] = node_h

#         # 3. Final projection to output dimension and L2-normalization
#         return {
#             ntype: F.normalize(self.head[ntype](h_n), p=2, dim=-1)
#             for ntype, h_n in h_dict.items()
#         }

#     def decode(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
#         return (z_src * z_dst).sum(dim=-1)