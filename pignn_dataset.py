#!/usr/bin/env python3
"""Dataset utilities for the PI-GNN reproducibility package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Dataset


class PIGNNDataset(Dataset):
    """Load graph samples saved as PyTorch Geometric Data objects.

    The released intermediate graph files store the graph topology and raw
    node/global features. Edge attributes are rebuilt on loading to include the
    southward-deviation term used by the PI-GNN model.
    """

    def __init__(self, data_path: str | Path, limit: int | None = None, require_y: bool = True):
        super().__init__()
        raw = torch.load(Path(data_path), map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or "samples" not in raw:
            raise ValueError("Expected a dictionary with a 'samples' field.")

        self.samples = raw["samples"]
        if limit is not None:
            self.samples = self.samples[:limit]
        self.metadata = raw.get("metadata", {})
        self.require_y = require_y

        for data in self.samples:
            data.edge_attr = self.rebuild_edge_attr(data)
            if not hasattr(data, "u"):
                raise ValueError("Each graph sample must contain global features 'u'.")
            if require_y and (not hasattr(data, "y") or data.y is None):
                raise ValueError("Each graph sample must contain irradiation labels 'y'.")

    def len(self) -> int:
        return len(self.samples)

    def get(self, idx: int):
        data = self.samples[idx]
        data.x = torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0)
        data.u = torch.nan_to_num(data.u, nan=0.0, posinf=0.0, neginf=0.0)
        if hasattr(data, "y") and data.y is not None:
            data.y = torch.nan_to_num(data.y, nan=0.0, posinf=0.0, neginf=0.0)
        data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=0.0, neginf=0.0)
        if data.u.dim() == 1:
            data.u = data.u.unsqueeze(0)
        return data

    @staticmethod
    def rebuild_edge_attr(data) -> torch.Tensor:
        """Rebuild six edge features from node positions and edge topology."""
        h = data.x[:, 0]
        a = data.x[:, 1]
        pos = data.x[:, 4:6]

        row, col = data.edge_index
        h_diff = h[col] - h[row]
        a_diff = a[col] - a[row]
        dx = pos[col, 0] - pos[row, 0]
        dy = pos[col, 1] - pos[row, 1]
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)

        angle = torch.atan2(dy, dx)
        cos_angle = torch.cos(angle)
        sin_angle = torch.sin(angle)
        bearing = (angle * 180 / np.pi + 360) % 360
        south_deviation = torch.abs(bearing - 180) / 180

        return torch.stack([h_diff, a_diff, dist, cos_angle, sin_angle, south_deviation], dim=1)
