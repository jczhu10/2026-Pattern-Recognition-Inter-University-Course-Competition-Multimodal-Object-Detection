# Dual-scale inference · online score 0.285

This experiment uses the archived depth-normalized `best.pt` with 1024 and 1280 pixel inference. It combines matching boxes by class at IoU 0.55, applies a final confidence threshold of 0.20 and keeps up to 100 boxes per image. No training was run for this experiment.

From the repository root, link the official dataset at `data/`, then prepare the original split and run inference using the project Python environment.

```shell
python -c "from train_yolo_3modal import prepare_train_val_split, DATA_CONFIG; prepare_train_val_split(DATA_CONFIG)"
python experiments/depthnorm-fusion/predict_depthnorm_fusion.py . outputs/depthnorm-fusion
```

`validation.json` records the 600-image validation comparison. The selected configuration scored 0.16134 mAP@50–95 on that split and 0.285 on the competition platform. The archived `results.zip` is the submitted prediction package. Rename it to `resuls.zip` for competition upload.
