#!/usr/bin/env python3
"""Compute the 60 PI-GNN candidate physical features from LOD1 building data.

The script is adapted for the released Shenzhen LOD1 source-data file. It
constructs the same unstandardized 60-dimensional feature table used for
SHAP-based feature attribution: target-building geometry, neighboring-building
morphology, obstruction descriptors, directional sectors, radial zones, and
sector-zone interactions.
"""

from __future__ import annotations

import argparse
from math import atan2, hypot, pi
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PACKAGE_DIR.parent.parent / "source_data" / "shenzhen_building_geometry_lod1.gpkg"
DEFAULT_OUTPUT = PACKAGE_DIR / "data" / "shenzhen_lod1_60_candidate_features.csv"

FEATURE_COLUMNS = (
    ["target_height", "target_area", "elongation", "orientation", "orient_diff_south"]
    + [
        "max_height",
        "mean_height",
        "std_height",
        "height_skew",
        "total_area",
        "gini_area",
        "pct_large_neighbors",
        "effective_obstruction",
        "sky_view_factor",
        "south_avg",
        "east_west_diff",
    ]
    + [f"sector_{i}" for i in range(8)]
    + [f"zone_{j}" for j in range(4)]
    + [f"sector_{i}_zone_{j}" for i in range(8) for j in range(4)]
)


def gini_coefficient(values: np.ndarray) -> float:
    """Return the Gini coefficient for non-negative values."""
    if values.size == 0:
        return 0.0
    x = np.sort(np.abs(values.astype(float)))
    total = x.sum()
    if total <= 0:
        return 0.0
    n = x.size
    cumx = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cumx) / total) / n)


def skewness(values: np.ndarray) -> float:
    """Return population skewness without requiring scipy."""
    if values.size < 3:
        return 0.0
    mean = values.mean()
    std = values.std()
    if std <= 1e-6:
        return 0.0
    return float(np.mean(((values - mean) / std) ** 3))


def polygon_shape_features(geom) -> tuple[float, float]:
    """Return footprint elongation and orientation from minimum rotated rectangle."""
    mrr = geom.minimum_rotated_rectangle
    coords = list(mrr.exterior.coords)[:4]
    if len(coords) < 4:
        return 0.0, 0.0

    d01 = hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
    d12 = hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
    long_side = max(d01, d12)
    short_side = min(d01, d12)
    elongation = long_side / (short_side + 1e-6)

    if d01 >= d12:
        vx = coords[1][0] - coords[0][0]
        vy = coords[1][1] - coords[0][1]
    else:
        vx = coords[2][0] - coords[1][0]
        vy = coords[2][1] - coords[1][1]
    orientation = atan2(vx, vy)
    return float(elongation), float(orientation)


def zero_neighbor_features() -> dict[str, float]:
    """Return zero-filled neighbor-dependent features."""
    return {col: 0.0 for col in FEATURE_COLUMNS[5:]}


def extract_features(
    buildings: gpd.GeoDataFrame,
    target_ids: list[str],
    *,
    id_col: str,
    height_col: str,
    radius: float,
) -> pd.DataFrame:
    """Compute 60 candidate features for target buildings."""
    buildings = buildings.copy()
    buildings[id_col] = buildings[id_col].astype(str)
    buildings[height_col] = buildings[height_col].astype(float)
    buildings = buildings.set_index(id_col, drop=False)
    sindex = buildings.sindex

    records: list[dict[str, float | str]] = []

    for bid in tqdm(target_ids, desc="Computing 60 features"):
        bid = str(bid)
        if bid not in buildings.index:
            continue

        target = buildings.loc[bid]
        geom = target.geometry
        if geom is None or geom.is_empty:
            continue

        centroid = geom.centroid
        target_height = float(target[height_col])
        target_area = float(geom.area)
        elongation, orientation = polygon_shape_features(geom)
        orient_diff_south = abs(orientation - pi)

        record: dict[str, float | str] = {
            "building_ID": bid,
            "target_height": target_height,
            "target_area": target_area,
            "elongation": elongation,
            "orientation": orientation,
            "orient_diff_south": orient_diff_south,
        }

        buffer_geom = centroid.buffer(radius)
        idxs = list(sindex.query(buffer_geom, predicate="intersects"))
        neighbors = buildings.iloc[idxs]
        neighbors = neighbors[neighbors.index.astype(str) != bid]
        neighbors = neighbors[neighbors[height_col].astype(float) >= target_height]

        if neighbors.empty:
            record.update(zero_neighbor_features())
            records.append(record)
            continue

        heights = neighbors[height_col].to_numpy(dtype=float)
        areas = neighbors.geometry.area.to_numpy(dtype=float)
        centroids = neighbors.geometry.centroid
        dxs = np.array([pt.x for pt in centroids], dtype=float) - centroid.x
        dys = np.array([pt.y for pt in centroids], dtype=float) - centroid.y
        distances = np.hypot(dxs, dys)
        weights = heights**1.5 * areas / (distances + 1.0)

        sectors = np.zeros(8, dtype=float)
        zones = np.zeros(4, dtype=float)
        sector_zone = np.zeros((8, 4), dtype=float)

        angles = (np.degrees(np.arctan2(dys, dxs)) + 360.0) % 360.0
        sector_ids = (angles // 45.0).astype(int) % 8
        zone_ids = np.minimum((distances / radius * 4.0).astype(int), 3)

        for weight, sector_id, zone_id in zip(weights, sector_ids, zone_ids):
            sectors[sector_id] += weight
            zones[zone_id] += weight
            sector_zone[sector_id, zone_id] += weight

        total_area = float(areas.sum())
        record.update(
            {
                "max_height": float(heights.max()),
                "mean_height": float(heights.mean()),
                "std_height": float(heights.std()),
                "height_skew": skewness(heights),
                "total_area": total_area,
                "gini_area": gini_coefficient(areas),
                "pct_large_neighbors": float(np.sum(areas >= np.percentile(areas, 95)) / len(areas)),
                "effective_obstruction": float(weights.sum()),
                "sky_view_factor": float(1.0 - total_area / (pi * radius**2)),
                "south_avg": float(np.mean([sectors[i] for i in (4, 5, 6)])),
                "east_west_diff": float(sectors[1] - sectors[7]),
            }
        )

        for i in range(8):
            record[f"sector_{i}"] = float(sectors[i])
        for j in range(4):
            record[f"zone_{j}"] = float(zones[j])
        for i in range(8):
            for j in range(4):
                record[f"sector_{i}_zone_{j}"] = float(sector_zone[i, j])

        records.append(record)

    columns = ["building_ID"] + FEATURE_COLUMNS
    return pd.DataFrame.from_records(records, columns=columns)


def load_target_ids(buildings: gpd.GeoDataFrame, id_col: str, ids_csv: str | None, limit: int | None) -> list[str]:
    if ids_csv:
        ids = pd.read_csv(ids_csv, dtype={id_col: str})
        if id_col not in ids.columns:
            raise ValueError(f"ID file must contain column '{id_col}'.")
        target_ids = ids[id_col].astype(str).drop_duplicates().tolist()
    else:
        target_ids = buildings[id_col].astype(str).drop_duplicates().tolist()

    if limit is not None:
        target_ids = target_ids[:limit]
    return target_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute 60 PI-GNN candidate features from LOD1 buildings.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input LOD1 building GPKG.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    parser.add_argument("--id-col", default="building_ID", help="Building ID column.")
    parser.add_argument("--height-col", default="Elevation", help="Building height column.")
    parser.add_argument("--radius", type=float, default=89.6, help="Obstruction radius in metres.")
    parser.add_argument("--ids-csv", default=None, help="Optional CSV containing target building IDs.")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    buildings = gpd.read_file(input_path)
    required = {args.id_col, args.height_col, "geometry"}
    missing = required - set(buildings.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    buildings = buildings[~buildings.geometry.is_empty & buildings.geometry.notna()].copy()
    target_ids = load_target_ids(buildings, args.id_col, args.ids_csv, args.limit)

    features = extract_features(
        buildings,
        target_ids,
        id_col=args.id_col,
        height_col=args.height_col,
        radius=args.radius,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    print(f"Saved {len(features)} records with {features.shape[1] - 1} features to: {output_path}")


if __name__ == "__main__":
    main()
