# PI-GNN Rooftop Solar Mapping Code

This repository contains the source code for the physics-informed graph neural
network (PI-GNN) workflow used for building-level rooftop solar irradiation
mapping under inter-building shading.

The repository intentionally contains source code only. It does not include
original building geometries, irradiation labels, training graphs, trained
model weights, or downstream analysis outputs. These files are excluded because
they contain non-public research data or derived results.

## Included workflow

- `calculate_lod1_60_features.py`: construct the 60 candidate physical and
  morphological features used for feature attribution.
- `build_pignn_graph_dataset.py`: construct localized graph samples from LOD1
  building geometry and optional irradiation labels.
- `pignn_model.py`: define the PI-GNN architecture and virtual-node pathway.
- `pignn_dataset.py`: load graph samples and rebuild edge attributes.
- `train_shenzhen.py`: train the Shenzhen PI-GNN model.
- `predict_shenzhen.py`: predict monthly and annual rooftop irradiation.
- `transfer_haikou.py`: freeze a trained backbone and fit a lightweight target
  city adaptation head.
- `pignn_utils.py`: shared preprocessing, metrics, and physical transformations.

## Environment

Create a Python environment with a PyTorch installation compatible with the
local PyTorch Geometric installation, then install:

```text
pip install -r requirements.txt
```

For GPU use, install the PyTorch and PyTorch Geometric builds appropriate for
the target CUDA version before installing the remaining packages.

## Input data interface

The scripts accept user-supplied data through command-line arguments. The
default examples expect a package-level `source_data/` directory containing:

- an LOD1 building GeoPackage with building IDs, heights, footprints, and
  geometry;
- a CSV of simulated monthly and annual irradiation labels.

The exact source data are not redistributed in this repository. Users should
replace the example paths with data for which they have the necessary rights.

## Example commands

Build candidate features:

```powershell
python calculate_lod1_60_features.py --input path/to/buildings.gpkg --output path/to/features.csv
```

Build graph samples:

```powershell
python build_pignn_graph_dataset.py --buildings path/to/buildings.gpkg --labels path/to/labels.csv --output path/to/graphs.pt
```

Train PI-GNN:

```powershell
python train_shenzhen.py --data path/to/trainval_graph.pt --output-dir path/to/model_output
```

Predict annual and monthly irradiation:

```powershell
python predict_shenzhen.py --data path/to/test_graph.pt --checkpoint path/to/shenzhen_pignn_backbone.pt --output path/to/predictions.csv
```

Transfer the frozen backbone to another city:

```powershell
python transfer_haikou.py --data path/to/target_graph.pt --backbone path/to/shenzhen_pignn_backbone.pt --output-dir path/to/transfer_output
```

## Reproducibility scope

The code documents the model architecture, feature construction, graph
construction, training, prediction, and cross-city transfer procedures. Full
numerical reproduction of the manuscript requires the corresponding source
geometries, physics-based labels, and trained checkpoints, which are not part
of this code-only repository.

## License and use

The repository is provided for peer review and research inspection. Please
contact the corresponding author before redistributing modified versions or
using the code in a commercial product.
