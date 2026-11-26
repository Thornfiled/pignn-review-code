#!/usr/bin/env python3
"""PI-GNN model used for rooftop irradiation prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool


class EnhancedJK(nn.Module):
    """Adaptive Jumping Knowledge aggregation across GNN layers."""

    def __init__(self, channels: int, n_layers: int = 4):
        super().__init__()
        self.attn = nn.Parameter(torch.ones(n_layers))
        self.proj = nn.Sequential(
            nn.Linear(channels * n_layers, 4 * channels),
            nn.ELU(),
            nn.Dropout(0.1),
        )
        self.weight_proj = nn.Linear(channels, 4 * channels)

    def forward(self, layer_outputs: list[torch.Tensor]) -> torch.Tensor:
        weights = F.softmax(self.attn, dim=0)
        weighted_sum = sum(w * out for w, out in zip(weights, layer_outputs))
        concat_feats = torch.cat(layer_outputs, dim=-1)
        return self.proj(concat_feats) + self.weight_proj(weighted_sum)


class ShadowGNN(nn.Module):
    """Graph neural network with a global-feature virtual-node pathway."""

    def __init__(
        self,
        in_channels: int = 6,
        edge_dim: int = 6,
        hidden_channels: int = 128,
        heads: int = 4,
        dropout: float = 0.2,
        num_global_feats: int = 6,
        out_dims: int = 13,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.dropout = dropout

        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        self.conv1 = GATv2Conv(hidden_channels, hidden_channels, edge_dim=edge_dim, heads=heads)
        self.norm1 = nn.LayerNorm(hidden_channels * heads)
        self.res_lin1 = nn.Linear(hidden_channels, hidden_channels * heads)

        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, edge_dim=edge_dim, heads=1)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.res_lin2 = nn.Linear(hidden_channels * heads, hidden_channels)

        self.conv3 = GATv2Conv(hidden_channels, hidden_channels, edge_dim=edge_dim, heads=1)
        self.norm3 = nn.LayerNorm(hidden_channels)
        self.conv4 = GATv2Conv(hidden_channels, hidden_channels, edge_dim=edge_dim, heads=1)
        self.norm4 = nn.LayerNorm(hidden_channels)
        self.conv5 = GATv2Conv(hidden_channels, hidden_channels, edge_dim=edge_dim, heads=1)
        self.norm5 = nn.LayerNorm(hidden_channels)

        self.jk = EnhancedJK(hidden_channels)
        self.global_processor = nn.Sequential(
            nn.Linear(num_global_feats, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_channels * 5, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, out_dims),
        )

    def encode_graph(self, data) -> torch.Tensor:
        x, edge_index, edge_attr, batch, u = data.x, data.edge_index, data.edge_attr, data.batch, data.u
        n_nodes = x.size(0)
        batch_size = int(batch.max()) + 1

        x0 = self.node_encoder(x)
        if u.dim() == 1:
            u = u.view(batch_size, -1)
        virt_init = self.global_processor(u)
        x_in = torch.cat([x0, virt_init], dim=0)

        virt_idx = torch.arange(n_nodes, n_nodes + batch_size, device=x.device)
        real_idx = torch.arange(n_nodes, device=x.device)
        to_virt = torch.stack([real_idx, virt_idx[batch]], dim=0)
        from_virt = torch.stack([virt_idx[batch], real_idx], dim=0)
        edge_index2 = torch.cat([edge_index, to_virt, from_virt], dim=1)

        n_virtual_edges = to_virt.size(1) * 2
        edge_attr2 = torch.cat(
            [edge_attr, edge_attr.new_zeros((n_virtual_edges, edge_attr.size(1)))],
            dim=0,
        )

        h1 = self.conv1(x_in, edge_index2, edge_attr2)
        h1 = self.norm1(h1 + self.res_lin1(x_in))
        h1 = F.elu(h1)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)

        h2 = self.conv2(h1, edge_index2, edge_attr2)
        h2 = self.norm2(h2 + self.res_lin2(h1))
        h2 = F.elu(h2)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)

        h3 = self.conv3(h2, edge_index2, edge_attr2)
        h3 = self.norm3(h3 + h2)
        h3 = F.elu(h3)
        h3 = F.dropout(h3, p=self.dropout, training=self.training)

        h4 = self.conv4(h3, edge_index2, edge_attr2)
        h4 = self.norm4(h4 + h3)
        h4 = F.elu(h4)
        h4 = F.dropout(h4, p=self.dropout, training=self.training)

        h5 = self.conv5(h4, edge_index2, edge_attr2)
        h5 = self.norm5(h5 + h4)
        h5 = F.elu(h5)
        h5 = F.dropout(h5, p=self.dropout, training=self.training)

        jk_out = self.jk([h2, h3, h4, h5])
        graph_jk = global_mean_pool(jk_out[:n_nodes], batch)
        return torch.cat([graph_jk, virt_init], dim=1)

    def forward(self, data) -> torch.Tensor:
        return self.regressor(self.encode_graph(data))

