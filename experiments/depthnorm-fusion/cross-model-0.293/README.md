# Cross-model inference · online score 0.293

The depth-normalized model runs at 1024 and 1280 pixels. The original baseline runs at 1024 with its original depth preprocessing. The pipeline fuses same-class boxes at IoU 0.55, applies a final confidence cutoff of 0.20 and keeps up to 100 detections per image.

The depth-normalized checkpoint is at `runs/rgbdt/rgbdt-depthnorm-50epoch/weights/best.pt`. The original checkpoint and its depth reader are archived here as `baseline-best.pt` and `baseline_multimodal.py`. The complete original inference environment is in `baseline-0.256` at commit `f6f237c`.

To reproduce from the repository root, link the official dataset at `data/` and supply a separate local checkout of `baseline-0.256` as the second argument. The script loads the original pipeline in a separate Python process.

```shell
python -c "from train_yolo_3modal import prepare_train_val_split, DATA_CONFIG; prepare_train_val_split(DATA_CONFIG)"
python experiments/depthnorm-fusion/predict_depthnorm_experimental.py . ../baseline-0.256 outputs/cross-model-0.293
```

On the original 600-image validation split, mAP@50–95 was 0.17028. The saved `results.zip` is the exact online submission payload with 1,000 TXT files and 4,383 detections. Rename it to `resuls.zip` for competition upload.
