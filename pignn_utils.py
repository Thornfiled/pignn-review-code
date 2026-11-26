#!/usr/bin/env python3
"""Shared utilities for PI-GNN training, prediction, and transfer."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score


SHENZHEN_CLEAR_SKY = np.array(
    [
        82.90500942,
        68.19765358,
        87.09556617,
        119.02159600,
        153.61618090,
        142.59466660,
        157.02097000,
        164.87696300,
        140.10099300,
        129.40650570,
        104.82141370,
        89.67863216,
        1439.33615,
    ],
    dtype=np.float32,
)

HAIKOU_CLEAR_SKY = np.array(
    [
        91.48510774,
        88.23296207,
        129.15113588,
        160.08496157,
        160.05303296,
        154.93310364,
        169.45707198,
        155.01916223,
        137.99323277,
        129.66330814,
        98.96498272,
        89.52525471,
        1564.563316,
    ],
    dtype=np.float32,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def residual_targets(y_actual: torch.Tensor, clear_sky: np.ndarray, device) -> torch.Tensor:
    clear = torch.tensor(clear_sky, dtype=torch.float32, device=device).view(1, -1)
    return clear - y_actual


def residual_to_actual(pred_residual: torch.Tensor | np.ndarray, clear_sky: np.ndarray):
    clear = torch.tensor(clear_sky, dtype=torch.float32, device=pred_residual.device).view(1, -1)
    return clear - pred_residual


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true[:, -1], y_pred[:, -1])))
    r2 = float(r2_score(y_true[:, -1], y_pred[:, -1]))
    return {"annual_rmse": rmse, "annual_r2": r2}


def save_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

