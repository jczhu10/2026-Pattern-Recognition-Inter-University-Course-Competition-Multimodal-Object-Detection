import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import sweep_baseline_confidence as scoring
from predict_baseline_test1000 import write_submission


def predict(model, images, size, iou, conf):
    predictions = {}
    source = [str(image) for image in sorted(images, key=lambda image: image.name)]
    results = model.predict(source=source, stream=True, imgsz=size, iou=iou, conf=conf,
                            max_det=100, device=0, verbose=False)
    for index, result in enumerate(results, 1):
        stem = Path(result.path).stem
        if stem in predictions:
            raise ValueError(f"Duplicate prediction for {stem}")
        predictions[stem] = [
            (int(category), tuple(float(format(value, "g")) for value in box), score)
            for category, box, score in zip(result.boxes.cls.tolist(), result.boxes.xywhn.tolist(),
                                            result.boxes.conf.tolist(), strict=True)
        ]
        if index % 100 == 0:
            print(f"imgsz={size} iou={iou} conf={conf}: {index}/{len(images)}", flush=True)
    if predictions.keys() != {image.stem for image in images}:
        raise ValueError("Prediction filenames differ from the source list")
    return predictions


def load_targets(images):
    targets = [defaultdict(list) for _ in range(12)]
    for image in images:
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                category, *box = map(float, line.split())
                targets[int(category)][image.stem].append(scoring.xyxy(*box))
    return [{stem: np.array(boxes) for stem, boxes in category.items()} for category in targets]


def evaluate(predictions, targets, size, iou, thresholds):
    scoring.CONFIDENCES = thresholds
    categories = [[] for _ in targets]
    for stem, rows in predictions.items():
        for category, box, score in rows:
            categories[category].append((score, stem, scoring.xyxy(*box)))
    aps = [scoring.score_category(truth, rows) for truth, rows in zip(targets, categories, strict=True)]
    for conf in thresholds:
        values = np.array([category[conf] for category in aps])
        yield dict(imgsz=size, iou=iou, conf=conf, map50_95=float(values.mean()), map50=float(values[:, 0].mean()))


def main(project, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.zip").exists():
        raise FileExistsError(output / "results.zip")
    sys.path.insert(0, str(project))
    from ultralytics import YOLO

    split = project / "ultralytics/cfg/datasets/splits/multimodal_val_30.txt"
    val = [Path(line) for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]
    visible = project / "data/Test1000/visible"
    test = [path for path in visible.iterdir() if path.is_file()]
    for images, count in ((val, 600), (test, 1000)):
        if len(images) != count or len({image.stem for image in images}) != count:
            raise ValueError(f"Expected {count} unique image names")
    model = YOLO(str(project / "runs/rgbdt/rgbdt-depthnorm-50epoch/weights/best.pt"))
    targets = load_targets(val)
    candidates = []
    settings = ((1024, 0.70, (0.25,)), (1024, 0.70, (0.20, 0.30)),
                (1280, 0.70, (0.20, 0.25, 0.30)), (1024, 0.60, (0.20, 0.25, 0.30)),
                (1024, 0.80, (0.20, 0.25, 0.30)))
    for size, iou, thresholds in settings:
        predictions = predict(model, val, size, iou, min(thresholds))
        candidates.extend(evaluate(predictions, targets, size, iou, thresholds))
        (output / "validation.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
        print(f"Validation: {candidates[-len(thresholds):]}", flush=True)
    best = max(candidates, key=lambda row: row["map50_95"])
    print(f"Selected: {best}", flush=True)
    predictions = predict(model, test, best["imgsz"], best["iou"], best["conf"])
    labels = output / "labels"
    labels.mkdir(exist_ok=True)
    for stem, rows in predictions.items():
        text = "".join(f"{category} " + " ".join(format(value, "g") for value in (*box, score)) + "\n"
                       for category, box, score in rows)
        (labels / f"{stem}.txt").write_text(text, encoding="utf-8")
    write_submission(visible, labels, output / "results.zip")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
