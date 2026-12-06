import json
import sys
from pathlib import Path

import numpy as np

from predict_baseline_test1000 import write_submission
from predict_depthnorm_tuned import evaluate, load_targets, predict
from sweep_baseline_confidence import box_ious, xyxy


CONFIDENCE = 0.20
INPUT_CONFIDENCE = 0.12
NMS_IOU = 0.60
MATCH_IOU = 0.55
UNMATCHED_WEIGHT = 0.80


def predict_flipped(model, images):
    from ultralytics.data.multimodal import read_three_modal_image

    predictions = {}
    batch_size = 4
    for offset in range(0, len(images), batch_size):
        batch = images[offset:offset + batch_size]
        source = [np.ascontiguousarray(read_three_modal_image(image)[:, ::-1]) for image in batch]
        outputs = model.predict(source=source, imgsz=1024, iou=NMS_IOU, conf=INPUT_CONFIDENCE,
                                max_det=100, device=0, verbose=False)
        for image, array, result in zip(batch, source, outputs, strict=True):
            if result.orig_shape != array.shape[:2] or array.shape[2] != 7:
                raise ValueError(f"Unexpected input shape for {image}")
            predictions[image.stem] = [
                (int(category), (1.0 - x, y, width, height), score)
                for category, (x, y, width, height), score in zip(
                    result.boxes.cls.tolist(), result.boxes.xywhn.tolist(), result.boxes.conf.tolist(), strict=True)
            ]
        if (offset + len(batch)) % 100 == 0:
            print(f"flip: {offset + len(batch)}/{len(images)}", flush=True)
    return predictions


def fuse_image(primary, secondary):
    fused = []
    secondary_classes = np.array([category for category, _, _ in secondary])
    secondary_boxes = np.array([xyxy(*box) for _, box, _ in secondary]).reshape(-1, 4)
    available = np.ones(len(secondary), dtype=bool)
    for category, box, score in sorted(primary, key=lambda row: row[2], reverse=True):
        candidates = np.flatnonzero(available & (secondary_classes == category))
        if not len(candidates):
            fused.append((category, box, score * UNMATCHED_WEIGHT))
            continue
        overlaps = box_ious(np.asarray(xyxy(*box)), secondary_boxes[candidates])
        best = int(overlaps.argmax())
        if overlaps[best] < MATCH_IOU:
            fused.append((category, box, score * UNMATCHED_WEIGHT))
            continue
        match = candidates[best]
        _, other_box, other_score = secondary[match]
        available[match] = False
        center_box = tuple((coord * score + other * other_score) / (score + other_score)
                           for coord, other in zip(box, other_box, strict=True))
        fused.append((category, center_box, (score + other_score) / 2))
    fused.extend((category, box, score * UNMATCHED_WEIGHT)
                 for keep, (category, box, score) in zip(available, secondary, strict=True) if keep)
    fused.sort(key=lambda row: row[2], reverse=True)
    return [row for row in fused if row[2] > CONFIDENCE][:100]


def fuse(primary, secondary):
    if primary.keys() != secondary.keys():
        raise ValueError("Inference views have different images")
    return {stem: fuse_image(rows, secondary[stem]) for stem, rows in primary.items()}


def main(project, output):
    import shutil

    sys.path.insert(0, str(project))
    from multimodal_config import WEIGHTS
    from ultralytics import YOLO

    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'results.zip'
    if archive.exists():
        raise FileExistsError(archive)
    split = project / 'ultralytics/cfg/datasets/splits/multimodal_val_30.txt'
    val = sorted(Path(line) for line in split.read_text(encoding='utf-8').splitlines() if line.strip())
    if len(val) != 600 or len({image.stem for image in val}) != 600:
        raise ValueError('Expected the original 600-image validation split')
    targets = load_targets(val)
    model = YOLO(str(WEIGHTS))
    original = predict(model, val, 1024, NMS_IOU, INPUT_CONFIDENCE)
    merged_flip = fuse(original, predict_flipped(model, val))
    larger = predict(model, val, 1280, NMS_IOU, INPUT_CONFIDENCE)
    merged_scale = fuse(original, larger)
    options = (("baseline", original, 1024), ("horizontal_flip", merged_flip, 1024),
               ("dual_scale", merged_scale, 1024), ("1280_single", larger, 1280))
    scores = []
    for name, rows, size in options:
        metrics = next(evaluate(rows, targets, size, NMS_IOU, (CONFIDENCE,)))
        if name == 'dual_scale':
            metrics['imgsz'] = [1024, 1280]
        scores.append(dict(name=name, **metrics))
    best = max(scores, key=lambda row: row['map50_95'])
    (output / 'validation.json').write_text(json.dumps(dict(scores=scores, selected=best), indent=2), encoding='utf-8')
    print(json.dumps(dict(scores=scores, selected=best)), flush=True)
    if best['name'] == 'baseline':
        baseline = output.parent / 'depthnorm-tuned/results.zip'
        shutil.copyfile(baseline, archive)
        return

    visible = project / 'data/Test1000/visible'
    test = sorted(path for path in visible.iterdir() if path.is_file())
    if len(test) != 1000 or len({image.stem for image in test}) != 1000:
        raise ValueError('Expected 1000 unique testing images')
    if best['name'] == '1280_single':
        predictions = predict(model, test, 1280, NMS_IOU, CONFIDENCE)
    else:
        primary = predict(model, test, 1024, NMS_IOU, INPUT_CONFIDENCE)
        secondary = (predict_flipped(model, test) if best['name'] == 'horizontal_flip'
                     else predict(model, test, 1280, NMS_IOU, INPUT_CONFIDENCE))
        predictions = fuse(primary, secondary)
    labels = output / 'labels'
    labels.mkdir(exist_ok=True)
    for stem, rows in predictions.items():
        text = ''.join(f"{category} " + ' '.join(format(value, 'g') for value in (*box, score)) + '\n'
                       for category, box, score in rows)
        (labels / f'{stem}.txt').write_text(text, encoding='utf-8')
    write_submission(visible, labels, archive)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve())
