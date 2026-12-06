import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


CONFIDENCES = (0.25, 0.10, 0.05, 0.01)
IOUS = np.linspace(0.50, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


def xyxy(x, y, w, h):
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def box_ious(box, targets):
    top_left = np.maximum(box[:2], targets[:, :2])
    bottom_right = np.minimum(box[2:], targets[:, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (targets[:, 2:] - targets[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def score_category(expected, predictions, *, include_recall=False):
    total = sum(len(boxes) for boxes in expected.values())
    if not total:
        raise ValueError("Validation split has no ground truth for a category")
    predictions.sort(key=lambda entry: -entry[0])
    scores = np.array([score for score, _, _ in predictions])
    matches = np.zeros((len(IOUS), len(predictions)), dtype=bool)
    used = {image: np.zeros((len(IOUS), len(boxes)), dtype=bool) for image, boxes in expected.items()}
    for index, (_, image, box) in enumerate(predictions):
        targets = expected.get(image)
        if targets is None:
            continue
        overlaps = box_ious(np.array(box), targets)
        for row, iou in enumerate(IOUS):
            available = np.where(used[image][row], -1.0, overlaps)
            match = int(available.argmax())
            if available[match] >= iou:
                matches[row, index] = used[image][row, match] = True

    aps = {}
    recalls = {}
    for confidence in CONFIDENCES:
        count = int((scores > confidence).sum())
        if not count:
            aps[confidence] = np.zeros(len(IOUS))
            recalls[confidence] = np.zeros(len(IOUS))
            continue
        tp = matches[:, :count].cumsum(axis=1)
        precision = tp / np.arange(1, count + 1)
        recall = tp / total
        recalls[confidence] = recall[:, -1]
        aps[confidence] = np.array([
            np.mean([
                row_precision[row_recall >= point].max(initial=0)
                for point in RECALL_POINTS
            ])
            for row_precision, row_recall in zip(precision, recall)
        ])
    return (aps, recalls) if include_recall else aps


def main(project, output):
    os.chdir(project)
    sys.path.insert(0, str(project))
    from ultralytics import YOLO
    from multimodal_config import WEIGHTS

    split = project / "ultralytics/cfg/datasets/splits/multimodal_val_30.txt"
    images = [Path(line) for line in split.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(images) == len({image.stem for image in images}) == 600
    expected = [defaultdict(list) for _ in range(12)]
    predicted = [[] for _ in range(12)]
    per_image = []
    for image in images:
        label_file = image.parent.parent / "labels" / (image.stem + ".txt")
        for line in label_file.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                cls, x, y, w, h = map(float, line.split())
                expected[int(cls)][image.stem].append(xyxy(x, y, w, h))
    for category in expected:
        for image, targets in category.items():
            category[image] = np.asarray(targets, dtype=float)

    source = [str(image) for image in sorted(images, key=lambda path: path.name)]
    seen = set()
    results = YOLO(str(WEIGHTS)).predict(
        source=source, stream=True, imgsz=1024, device=0, conf=0.01,
        max_det=100, verbose=False
    )
    for index, result in enumerate(results, 1):
        image = Path(result.path).stem
        if image in seen:
            raise ValueError(f"Duplicate prediction: {image}")
        seen.add(image)
        confidences = []
        coords = result.boxes.xywhn.cpu().tolist()
        for category, score, box in zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist(), coords):
            score = float(format(score, "g"))
            box = xyxy(*(float(format(value, "g")) for value in box))
            predicted[int(category)].append((score, image, box))
            confidences.append(score)
        per_image.append(confidences)
        if index % 100 == 0:
            print(f"Predicted {index}/600", flush=True)
    if seen != {image.stem for image in images}:
        raise ValueError("Prediction coverage differs from validation split")

    all_aps = [score_category(targets, detections) for targets, detections in zip(expected, predicted)]
    summary = {}
    for confidence in CONFIDENCES:
        aps = np.array([category[confidence] for category in all_aps])
        counts = [sum(value > confidence for value in scores) for scores in per_image]
        summary[str(confidence)] = dict(
            map50_95=float(aps.mean()), map50=float(aps[:, 0].mean()),
            map75=float(aps[:, 5].mean()), detections=sum(counts),
            empty=sum(count == 0 for count in counts),
        )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
