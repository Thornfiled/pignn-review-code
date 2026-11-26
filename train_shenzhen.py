#!/usr/bin/env python3
"""Train PI-GNN on Shenzhen graph samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from pignn_dataset import PIGNNDataset
from pignn_model import ShadowGNN
from pignn_utils import SHENZHEN_CLEAR_SKY, regression_metrics, residual_targets, residual_to_actual, save_json, set_seed


def evaluate(model: ShadowGNN, loader: DataLoader, clear_sky: np.ndarray, device) -> dict[str, float]:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            pred_actual = residual_to_actual(model(data), clear_sky)
            preds.append(pred_actual.cpu().numpy())
            trues.append(data.y.cpu().numpy())
    return regression_metrics(np.concatenate(trues), np.concatenate(preds))


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    dataset = PIGNNDataset(args.data, limit=args.limit, require_y=True)
    indices = np.arange(len(dataset))
    train_idx, val_idx = train_test_split(indices, test_size=args.val_ratio, random_state=args.seed)
    train_subset = torch.utils.data.Subset(dataset, train_idx.tolist())
    val_subset = torch.utils.data.Subset(dataset, val_idx.tolist())

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, drop_last=len(train_subset) > args.batch_size)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)

    model = ShadowGNN(hidden_channels=args.hidden_channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.MSELoss()

    best_rmse = float("inf")
    best_metrics = {}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "shenzhen_pignn_backbone.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for data in train_loader:
            data = data.to(device)
            target_residual = residual_targets(data.y, SHENZHEN_CLEAR_SKY, device)
            optimizer.zero_grad()
            pred_residual = model(data)
            loss = loss_fn(pred_residual, target_residual) + args.residual_l1 * pred_residual.abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())

        metrics = evaluate(model, val_loader, SHENZHEN_CLEAR_SKY, device)
        if metrics["annual_rmse"] < best_rmse:
            best_rmse = metrics["annual_rmse"]
            best_metrics = metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "hidden_channels": args.hidden_channels,
                        "dropout": args.dropout,
                        "out_dims": 13,
                    },
                    "clear_sky": SHENZHEN_CLEAR_SKY.tolist(),
                },
                checkpoint_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"loss={total_loss / max(len(train_loader), 1):.4f} "
            f"val_rmse={metrics['annual_rmse']:.3f} "
            f"val_r2={metrics['annual_r2']:.3f}"
        )

    save_json(
        {
            "data": str(Path(args.data).resolve()),
            "n_samples": len(dataset),
            "n_train": len(train_subset),
            "n_val": len(val_subset),
            "best_validation_metrics": best_metrics,
            "checkpoint": str(checkpoint_path.resolve()),
        },
        output_dir / "shenzhen_training_summary.json",
    )
    print(f"Saved best checkpoint to: {checkpoint_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PI-GNN on Shenzhen graph samples.")
    parser.add_argument("--data", default="data/shenzhen_trainval_graph.pt")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--residual-l1", type=float, default=0.01)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

