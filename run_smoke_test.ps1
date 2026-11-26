$ErrorActionPreference = "Stop"

python build_pignn_graph_dataset.py --limit 10 --output outputs/smoke_graph_from_lod1_10.pt
python train_shenzhen.py --limit 80 --epochs 1 --batch-size 16 --hidden-channels 32 --output-dir models/smoke --cpu
python predict_shenzhen.py --data data/shenzhen_independent_test_graph.pt --checkpoint models/smoke/shenzhen_pignn_backbone.pt --output outputs/smoke_shenzhen_predictions.csv --limit 50 --batch-size 25 --cpu
python transfer_haikou.py --data data/haikou_transfer_graph.pt --backbone models/smoke/shenzhen_pignn_backbone.pt --output-dir models/smoke --limit 80 --epochs 1 --batch-size 32 --head-hidden 64 --cpu

