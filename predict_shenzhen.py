#!/usr/bin/env python3
"""Run PI-GNN inference on graph samples and export rooftop irradiation predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from pignn_dataset import PIGNNDataset
from pignn_model import ShadowGNN
from pignn_utils import regression_metrics, residual_to_actual, save_json


PREDICTION_COLUMNS = [f"month_{i:02d}_pred" for i in range(1, 13)] + ["annual_pred"]


def load_model(checkpoint_path: str | Path, device) -> tuple[ShadowGNN, np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    model = ShadowGNN(
        hidden_channels=int(config.get("hidden_channels", 128)),
        dropout=float(config.get("dropout", 0.2)),
    ).to(device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    clear_sky = checkpoint.get("clear_sky") if isinstance(checkpoint, dict) else None
    if clear_sky is None:
        from pignn_utils import SHENZHEN_CLEAR_SKY

        clear_sky = SHENZHEN_CLEAR_SKY
    return model, np.array(clear_sky, dtype=np.float32)


def load_models(args: argparse.Namespace, device) -> tuple[list[ShadowGNN], np.ndarray]:
    if args.checkpoint_dir:
        checkpoint_paths = sorted(Path(args.checkpoint_dir).glob("*.pt"))
        if not checkpoint_paths:
            raise FileNotFoundError(f"No .pt checkpoint files found in {args.checkpoint_dir}")
    else:
        checkpoint_paths = [Path(args.checkpoint)]

    models = []
    clear_sky = None
    for path in checkpoint_paths:
        model, clear = load_model(path, device)
        models.append(model)
        clear_sky = clear
    return models, clear_sky


def predict(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = PIGNNDataset(args.data, limit=args.limit, require_y=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    models, clear_sky = load_models(args, device)

    all_ids, all_preds, all_true = [], [], []
    with torch.no_grad():
        for data in loader:
            batch_list = data.to_data_list()
            data = data.to(device)
            pred_residuals = [model(data) for model in models]
            pred_residual = torch.stack(pred_residuals, dim=0).mean(dim=0)
            pred_actual = residual_to_actual(pred_residual, clear_sky)
            clear = torch.tensor(clear_sky, dtype=torch.float32, device=device).view(1, -1)
            pred_actual = torch.minimum(torch.clamp_min(pred_actual, 0.0), clear)
            all_ids.extend([getattr(item, "building_id", str(i)) for i, item in enumerate(batch_list)])
            all_preds.append(pred_actual.cpu().numpy())
            if hasattr(data, "y") and data.y is not None:
                all_true.append(data.y.cpu().numpy())

    pred = np.concatenate(all_preds)
    output = pd.DataFrame(pred, columns=PREDICTION_COLUMNS)
    output.insert(0, "building_ID", all_ids)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    summary = {"n_samples": len(output), "prediction_csv": str(output_path.resolve())}
    if all_true:
        summary["metrics"] = regression_metrics(np.concatenate(all_true), pred)
    save_json(summary, output_path.with_suffix(".summary.json"))
    print(f"Saved predictions to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict rooftop irradiation with a trained PI-GNN checkpoint.")
    parser.add_argument("--data", default="data/shenzhen_independent_test_graph.pt")
    parser.add_argument("--checkpoint", default="models/shenzhen_pignn_backbone.pt")
    parser.add_argument("--checkpoint-dir", default=None, help="Optional directory of backbone checkpoints for ensemble prediction.")
    parser.add_argument("--output", default="outputs/shenzhen_independent_test_predictions.csv")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())
