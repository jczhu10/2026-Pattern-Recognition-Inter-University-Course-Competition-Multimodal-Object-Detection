import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from predict_baseline_test1000 import write_submission
from predict_depthnorm_fusion import CONFIDENCE, INPUT_CONFIDENCE, NMS_IOU, fuse, fuse_image
from predict_depthnorm_tuned import evaluate, load_targets, predict
from sweep_baseline_confidence import box_ious, xyxy


def suppress(rows, threshold=0.60):
    kept = []
    by_class = {}
    for category, box, score in sorted(rows, key=lambda row: row[2], reverse=True):
        corners = np.asarray(xyxy(*box))
        previous = by_class.setdefault(category, [])
        if previous and (box_ious(corners, np.asarray(previous)) > threshold).any():
            continue
        previous.append(corners)
        kept.append((category, box, score))
    return kept[:100]


def predict_tiles(model, images):
    from ultralytics.data.multimodal import read_three_modal_image

    predictions = {}
    for index, image in enumerate(images, 1):
        full = read_three_modal_image(image)
        height, width, channels = full.shape
        if channels != 7:
            raise ValueError(f'Expected seven aligned channels for {image}')
        tile_height, tile_width = round(height * 0.60), round(width * 0.60)
        offsets = [(left, top) for top in (0, height - tile_height) for left in (0, width - tile_width)]
        tiles = [np.ascontiguousarray(full[top:top + tile_height, left:left + tile_width])
                 for left, top in offsets]
        rows = []
        results = model.predict(source=tiles, imgsz=896, iou=NMS_IOU, conf=INPUT_CONFIDENCE,
                                max_det=100, device=0, verbose=False)
        for (left, top), result in zip(offsets, results, strict=True):
            boxes = result.boxes.xywhn.tolist()
            classes = result.boxes.cls.tolist()
            confidences = result.boxes.conf.tolist()
            for category, (center_x, center_y, box_width, box_height), score in zip(classes, boxes, confidences, strict=True):
                x_min, y_min, x_max, y_max = xyxy(center_x, center_y, box_width, box_height)
                if ((left > 0 and x_min <= 0.015) or (left + tile_width < width and x_max >= 0.985)
                        or (top > 0 and y_min <= 0.015) or (top + tile_height < height and y_max >= 0.985)):
                    continue
                box = ((left + center_x * tile_width) / width, (top + center_y * tile_height) / height,
                       box_width * tile_width / width, box_height * tile_height / height)
                rows.append((int(category), box, score))
        predictions[image.stem] = suppress(rows)
        if index % 100 == 0:
            print(f'Overlapping crops: {index}/{len(images)}', flush=True)
    return predictions


def combine_tiles(base, tiles):
    if base.keys() != tiles.keys():
        raise ValueError('Full and tiled image lists must match')
    return {stem: suppress(rows + [(category, box, adjusted) for category, box, score in tiles[stem]
                                   if box[2] * box[3] <= 0.04 and (adjusted := 0.80 * score) > CONFIDENCE])
            for stem, rows in base.items()}


def legacy_predict(legacy, images, output):
    manifest = output.with_suffix('.txt')
    manifest.write_text('\n'.join(str(image) for image in images), encoding='utf-8')
    try:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), 'legacy', str(legacy),
                        str(manifest), str(output)], cwd=legacy, check=True)
        return json.loads(output.read_text(encoding='utf-8'))
    finally:
        manifest.unlink(missing_ok=True)
        output.unlink(missing_ok=True)


def run_legacy(legacy, manifest, output):
    sys.path.insert(0, str(legacy))
    from ultralytics import YOLO

    images = [Path(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
    weights = legacy / 'runs/rgbdt/rgbdt-50epoch/weights/best.pt'
    model = YOLO(str(weights))
    rows = predict(model, images, 1024, NMS_IOU, INPUT_CONFIDENCE)
    output.write_text(json.dumps(rows), encoding='utf-8')


def load_cached(destination, predict_view):
    if destination.exists():
        return json.loads(destination.read_text(encoding='utf-8'))
    rows = predict_view()
    staged = destination.with_suffix('.tmp')
    staged.write_text(json.dumps(rows), encoding='utf-8')
    staged.replace(destination)
    return rows


def predict_base(model, images, directory, split):
    first = load_cached(directory / f'{split}-1024.json', lambda: predict(model, images, 1024, NMS_IOU, INPUT_CONFIDENCE))
    second = load_cached(directory / f'{split}-1280.json', lambda: predict(model, images, 1280, NMS_IOU, INPUT_CONFIDENCE))
    return fuse(first, second)


def main(project, legacy, output):
    sys.path.insert(0, str(project))
    from multimodal_config import WEIGHTS
    from ultralytics import YOLO

    output.mkdir(parents=True, exist_ok=True)
    if (output / 'results.zip').exists():
        raise FileExistsError(output / 'results.zip')
    split = project / 'ultralytics/cfg/datasets/splits/multimodal_val_30.txt'
    val = sorted(Path(line) for line in split.read_text(encoding='utf-8').splitlines() if line.strip())
    if len(val) != 600 or len({image.stem for image in val}) != 600:
        raise ValueError('Expected the original 600-image validation split')
    targets = load_targets(val)
    model = YOLO(str(WEIGHTS))
    base = predict_base(model, val, output, 'val')
    old = load_cached(output / 'val-legacy.json', lambda: legacy_predict(legacy, val, output / 'legacy-raw.json'))
    tiles = load_cached(output / 'val-tiles.json', lambda: predict_tiles(model, val))
    older_model_fusion = {stem: suppress(fuse_image(rows, old[stem])) for stem, rows in base.items()}
    tile_augmentation = combine_tiles(base, tiles)
    variants = {'dual_scale_0285': base, 'overlapping_tiles': tile_augmentation, 'cross_model': older_model_fusion}
    scores = {name: next(evaluate(rows, targets, 1024, NMS_IOU, (CONFIDENCE,))) for name, rows in variants.items()}
    best = max(scores, key=lambda name: scores[name]['map50_95'])
    (output / 'validation.json').write_text(json.dumps(dict(scores=scores, selected=best), indent=2), encoding='utf-8')
    print(json.dumps(dict(scores=scores, selected=best)), flush=True)
    if best == 'dual_scale_0285':
        return

    visible = project / 'data/Test1000/visible'
    test = sorted(path for path in visible.iterdir() if path.is_file())
    if len(test) != 1000 or len({image.stem for image in test}) != 1000:
        raise ValueError('Expected 1000 unique testing images')
    base = predict_base(model, test, output, 'test')
    if best == 'overlapping_tiles':
        tiles = load_cached(output / 'test-tiles.json', lambda: predict_tiles(model, test))
        predictions = combine_tiles(base, tiles)
    else:
        old = load_cached(output / 'test-legacy.json', lambda: legacy_predict(legacy, test, output / 'legacy-raw.json'))
        predictions = {stem: suppress(fuse_image(rows, old[stem])) for stem, rows in base.items()}
    labels = output / 'labels'
    labels.mkdir(exist_ok=True)
    for stem, rows in predictions.items():
        text = ''.join(f"{category} " + ' '.join(format(value, 'g') for value in (*box, score)) + '\n'
                       for category, box, score in rows)
        (labels / f'{stem}.txt').write_text(text, encoding='utf-8')
    write_submission(visible, labels, output / 'results.zip')


if __name__ == '__main__':
    if sys.argv[1] == 'legacy':
        run_legacy(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        main(*(Path(argument).resolve() for argument in sys.argv[1:]))
