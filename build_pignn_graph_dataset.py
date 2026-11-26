#!/usr/bin/env python3
"""Build PI-GNN graph-structured samples from the released LOD1 building data.

Each output sample is a PyTorch Geometric Data object containing:
    x:          node features for the target building and neighboring buildings
    edge_index: directed target-neighbor graph connectivity
    edge_attr:  edge features describing pairwise geometry and direction
    u:          six global physical features selected from the 60-feature pool
    y:          optional monthly and annual irradiation labels

The six global features are computed as unstandardized physical descriptors by
calling calculate_lod1_60_features.py, so the graph-construction workflow is
linked to the released feature-generation code rather than a separately stored
feature table.
"""

from __future__ import annotations

import argparse
from math import atan2, hypot
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

from calculate_lod1_60_features import extract_features


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_BUILDINGS = PACKAGE_DIR.parent.parent / "source_data" / "shenzhen_building_geometry_lod1.gpkg"
DEFAULT_LABELS = PACKAGE_DIR.parent.parent / "source_data" / "shenzhen_training_validation_radiation_labels.csv"
DEFAULT_OUTPUT = PACKAGE_DIR / "data" / "shenzhen_graph_from_lod1.pt"

GLOBAL_FEATURES = [
    "max_height",
    "target_height",
    "std_height",
    "height_skew",
    "effective_obstruction",
    "mean_height",
]

LABEL_COLUMNS = [f"month_{i:02d}_rad" for i in range(1, 13)] + ["avg_radiation"]


def shape_features(geom) -> tuple[float, float]:
    """Return elongation and orientation of a footprint."""
    mrr = geom.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:4]
    if len(coords) < 4:
        return 0.0, 0.0

    d01 = hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    d12 = hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    elongation = max(d01, d12) / (min(d01, d12) + 1e-6)

    if d01 >= d12:
        vx = coords[1][0] - coords[0][0]
        vy = coords[1][1] - coords[0][1]
    else:
        vx = coords[2][0] - coords[1][0]
        vy = coords[2][1] - coords[1][1]
    orientation = atan2(vx, vy)
    return float(elongation), float(orientation)


def build_edges(target, target_centroid, neighbors) -> tuple[torch.Tensor, torch.Tensor]:
    """Create bidirectional star-graph edges between the target and neighbors."""
    num_neighbors = len(neighbors)
    forward = [[i, 0] for i in range(1, num_neighbors + 1)]
    reverse = [[0, i] for i in range(1, num_neighbors + 1)]
    edge_index = torch.tensor(forward + reverse, dtype=torch.long).t().contiguous()

    raw_attrs = []
    for _, nb in neighbors.iterrows():
        geom_n = nb.geometry
        centroid_n = geom_n.centroid
        dx = centroid_n.x - target_centroid.x
        dy = centroid_n.y - target_centroid.y
        dist = hypot(dx, dy)
        height_diff = float(nb.Elevation - target.Elevation)
        area_diff = float(geom_n.area - target.geometry.area)
        raw_attrs.append([height_diff, area_diff, dx, dy, dist])
        raw_attrs.append([-height_diff, -area_diff, -dx, -dy, dist])

    edge_attr = []
    for height_diff, area_diff, dx, dy, dist in raw_attrs:
        angle = atan2(dy, dx)
        edge_attr.append([height_diff, area_diff, dist, np.cos(angle), np.sin(angle)])

    return edge_index, torch.tensor(edge_attr, dtype=torch.float32)


def load_labels(label_path: Path | None) -> pd.DataFrame | None:
    if label_path is None:
        return None
    labels = pd.read_csv(label_path, dtype={"building_ID": str})
    missing = [col for col in ["building_ID", *LABEL_COLUMNS] if col not in labels.columns]
    if missing:
        raise ValueError(f"Label file is missing required columns: {missing}")
    labels = labels.drop_duplicates("building_ID", keep="first").set_index("building_ID")
    return labels


def build_graph_dataset(
    building_path: Path,
    output_path: Path,
    *,
    label_path: Path | None,
    id_col: str,
    height_col: str,
    radius: float,
    limit: int | None,
) -> None:
    buildings = gpd.read_file(building_path)
    required = {id_col, height_col, "geometry"}
    missing = required - set(buildings.columns)
    if missing:
        raise ValueError(f"Missing required columns in building file: {sorted(missing)}")

    buildings = buildings[~buildings.geometry.is_empty & buildings.geometry.notna()].copy()
    buildings[id_col] = buildings[id_col].astype(str)
    buildings[height_col] = buildings[height_col].astype(float)

    labels = load_labels(label_path)
    if labels is not None:
        target_ids = labels.index.tolist()
    else:
        target_ids = buildings[id_col].drop_duplicates().tolist()
    if limit is not None:
        target_ids = target_ids[:limit]

    global_feature_table = extract_features(
        buildings,
        target_ids,
        id_col=id_col,
        height_col=height_col,
        radius=radius,
    ).set_index("building_ID")
    global_feature_table = global_feature_table[~global_feature_table.index.duplicated(keep="first")]

    missing_global = [col for col in GLOBAL_FEATURES if col not in global_feature_table.columns]
    if missing_global:
        raise ValueError(f"Missing global feature columns: {missing_global}")

    buildings = buildings.set_index(id_col, drop=False)
    sindex = buildings.sindex
    samples = []
    error_log = {"missing": 0, "invalid_geom": 0, "no_neighbors": 0, "missing_global": 0}

    for target_id in tqdm(target_ids, desc="Building PI-GNN graphs"):
        target_id = str(target_id)
        if target_id not in buildings.index:
            error_log["missing"] += 1
            continue
        if target_id not in global_feature_table.index:
            error_log["missing_global"] += 1
            continue

        target = buildings.loc[target_id]
        geom_t = target.geometry
        if geom_t is None or geom_t.is_empty:
            error_log["invalid_geom"] += 1
            continue

        centroid = geom_t.centroid
        buffer_geom = centroid.buffer(radius)
        idxs = list(sindex.query(buffer_geom, predicate="intersects"))
        neighbors = buildings.iloc[idxs]
        neighbors = neighbors[neighbors.index.astype(str) != target_id]
        if neighbors.empty:
            error_log["no_neighbors"] += 1
            continue

        node_features = []
        elong_t, orient_t = shape_features(geom_t)
        node_features.append(
            torch.tensor(
                [float(target[height_col]), float(geom_t.area), elong_t, orient_t, 0.0, 0.0],
                dtype=torch.float32,
            )
        )

        for _, nb in neighbors.iterrows():
            geom_n = nb.geometry
            centroid_n = geom_n.centroid
            dx = centroid_n.x - centroid.x
            dy = centroid_n.y - centroid.y
            elong_n, orient_n = shape_features(geom_n)
            node_features.append(
                torch.tensor(
                    [float(nb[height_col]), float(geom_n.area), elong_n, orient_n, dx, dy],
                    dtype=torch.float32,
                )
            )

        x = torch.stack(node_features, dim=0)
        edge_index, edge_attr = build_edges(target, centroid, neighbors)
        u = torch.tensor(global_feature_table.loc[target_id, GLOBAL_FEATURES].to_numpy(dtype=np.float32))

        data_kwargs = {
            "x": x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "u": u,
        }
        if labels is not None and target_id in labels.index:
            y = torch.tensor(labels.loc[target_id, LABEL_COLUMNS].to_numpy(dtype=np.float32)).unsqueeze(0)
            data_kwargs["y"] = y

        data = Data(**data_kwargs)
        data.building_id = target_id
        samples.append(data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "num_node_feats": 6,
        "edge_dim": 5,
        "global_features": GLOBAL_FEATURES,
        "global_feature_standardization": "none; unstandardized physical values are used",
        "label_columns": LABEL_COLUMNS if labels is not None else None,
        "radius_m": radius,
        "error_log": error_log,
    }
    torch.save({"samples": samples, "metadata": metadata}, output_path)
    print(f"Saved {len(samples)} graph samples to: {output_path}")
    print(f"Error log: {error_log}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PI-GNN graph-structured samples from LOD1 data.")
    parser.add_argument("--buildings", default=str(DEFAULT_BUILDINGS), help="Input LOD1 building GPKG.")
    parser.add_argument("--labels", default=str(DEFAULT_LABELS), help="Optional irradiation label CSV.")
    parser.add_argument("--no-labels", action="store_true", help="Build graph samples without y labels.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output .pt file.")
    parser.add_argument("--id-col", default="building_ID", help="Building ID column in the LOD1 file.")
    parser.add_argument("--height-col", default="Elevation", help="Building height column in the LOD1 file.")
    parser.add_argument("--radius", type=float, default=89.6, help="Neighborhood radius in metres.")
    parser.add_argument("--limit", type=int, default=None, help="Optional target limit for testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label_path = None if args.no_labels else Path(args.labels)
    build_graph_dataset(
        Path(args.buildings),
        Path(args.output),
        label_path=label_path,
        id_col=args.id_col,
        height_col=args.height_col,
        radius=args.radius,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
