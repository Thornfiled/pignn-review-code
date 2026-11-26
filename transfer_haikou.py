#!/usr/bin/env python3
"""Transfer the Shenzhen PI-GNN backbone to Haikou using a lightweight MLP head."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from pignn_dataset import PIGNNDataset
from pignn_model import ShadowGNN
from pignn_utils import HAIKOU_CLEAR_SKY, regression_metrics, residual_to_actual, save_json, set_seed


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 13):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_backbone(checkpoint_path: str | Path, device) -> ShadowGNN:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("model_config", {}) if isinstance(checkpoint, dict) else {}
    model = ShadowGNN(
        hidden_channels=int(config.get("hidden_channels", 128)),
        dropout=float(config.get("dropout", 0.2)),
    ).to(device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_backbones(args: argparse.Namespace, device) -> list[ShadowGNN]:
    if args.backbone_dir:
        checkpoint_paths = sorted(Path(args.backbone_dir).glob("*.pt"))
        if not checkpoint_paths:
            raise FileNotFoundError(f"No .pt backbone files found in {args.backbone_dir}")
    else:
        checkpoint_paths = [Path(args.backbone)]
    return [load_backbone(path, device) for path in checkpoint_paths]


def extract_backbone_features(model: ShadowGNN, dataset: PIGNNDataset, batch_size: int, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features, labels = [], []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            features.append(model.encode_graph(data).cpu())
            labels.append(data.y.cpu())
    return torch.cat(features, dim=0), torch.cat(labels, dim=0)


def train_transfer_head(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    dataset = PIGNNDataset(args.data, limit=args.limit, require_y=True)
    backbones = load_backbones(args, device)
    encoded = []
    y_actual = None
    for backbone in backbones:
        x_fold, y_actual = extract_backbone_features(backbone, dataset, args.batch_size, device)
        encoded.append(x_fold)
    x_all = torch.stack(encoded, dim=0).mean(dim=0)
    y_shadow = torch.tensor(HAIKOU_CLEAR_SKY, dtype=torch.float32).view(1, -1) - y_actual

    idx = np.arange(len(dataset))
    train_idx, test_idx = train_test_split(idx, test_size=args.test_ratio, random_state=args.seed)
    x_train = x_all[train_idx].to(device)
    y_train = y_shadow[train_idx].to(device)
    x_test = x_all[test_idx].to(device)
    y_test_actual = y_actual[test_idx].numpy()

    head = MLPHead(in_dim=x_all.size(1), hidden=args.head_hidden).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        head.train()
        optimizer.zero_grad()
        pred = head(x_train)
        loss = loss_fn(pred, y_train)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch == args.epochs or epoch % args.print_every == 0:
            head.eval()
            with torch.no_grad():
                pred_actual = residual_to_actual(head(x_test), HAIKOU_CLEAR_SKY).cpu().numpy()
            metrics = regression_metrics(y_test_actual, pred_actual)
            print(
                f"epoch={epoch:03d} loss={loss.item():.4f} "
                f"test_rmse={metrics['annual_rmse']:.3f} test_r2={metrics['annual_r2']:.3f}"
            )

    head.eval()
    with torch.no_grad():
        pred_actual = residual_to_actual(head(x_test), HAIKOU_CLEAR_SKY).cpu().numpy()
    metrics = regression_metrics(y_test_actual, pred_actual)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "haikou_transfer_head.pt"
    torch.save(
        {
            "head_state_dict": head.state_dict(),
            "head_config": {"in_dim": x_all.size(1), "hidden": args.head_hidden, "out_dim": 13},
            "clear_sky": HAIKOU_CLEAR_SKY.tolist(),
            "backbone": str(Path(args.backbone).resolve()) if not args.backbone_dir else None,
            "backbone_dir": str(Path(args.backbone_dir).resolve()) if args.backbone_dir else None,
        },
        head_path,
    )
    save_json(
        {
            "data": str(Path(args.data).resolve()),
            "n_samples": len(dataset),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "test_metrics": metrics,
            "head_checkpoint": str(head_path.resolve()),
            "n_backbones": len(backbones),
        },
        output_dir / "haikou_transfer_summary.json",
    )
    print(f"Saved transfer head to: {head_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transfer Shenzhen PI-GNN backbone to Haikou.")
    parser.add_argument("--data", default="data/haikou_transfer_graph.pt")
    parser.add_argument("--backbone", default="models/shenzhen_pignn_backbone.pt")
    parser.add_argument("--backbone-dir", default=None, help="Optional directory of frozen Shenzhen backbone checkpoints.")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train_transfer_head(parse_args())
