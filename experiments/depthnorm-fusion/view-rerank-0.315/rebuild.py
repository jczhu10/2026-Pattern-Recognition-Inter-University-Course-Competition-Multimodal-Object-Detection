"""Rebuild the 0.315 archive from the previous prediction package and three inference views."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
FUSION = HERE.parent
sys.path.insert(0, str(FUSION))
from predict_depthnorm_experimental import load_cached, legacy_predict
from predict_depthnorm_tuned import predict
from sweep_baseline_confidence import box_ious, xyxy


def predictions(path):
    with ZipFile(path) as archive:
        return {name: [(int(fields[0]), tuple(map(float, fields[1:5])), float(fields[5]))
                       for line in archive.read(name).splitlines() if (fields := line.split())]
                for name in archive.namelist()}


def score_box(category, box, score, rule, evidence):
    method, weight = rule
    coords = np.asarray(xyxy(*box))
    votes = []
    for view in evidence:
        candidates = view.get(category)
        if candidates is None:
            continue
        overlaps = box_ious(coords, candidates[:, :4])
        rank = overlaps * np.sqrt(candidates[:, 4])
        rank[overlaps < 0.5] = 0
        winner = rank.argmax()
        if rank[winner] > 0:
            iou, confidence = overlaps[winner], candidates[winner, 4]
            votes.append(iou**2 if method == 'agreement' else iou * confidence)
    return (1 - weight) * score + weight * sum(votes) / len(evidence)


def rebuild(views, destination):
    original = predictions(HERE / 'previous-results.zip')
    report = json.loads((HERE / 'validation.json').read_text(encoding='utf-8'))
    rules = {int(category): rule for category, rule in report['rules'].items()}
    expected = {Path(name).stem for name in original}
    if len(expected) != 1000 or any(view.keys() != expected for view in views):
        raise ValueError('Expected matching predictions for all 1000 test images')
    with ZipFile(HERE / 'previous-results.zip') as metadata, ZipFile(destination, 'x') as archive:
        for entry in metadata.infolist():
            stem = Path(entry.filename).stem
            evidence = []
            for view in views:
                indexed = {}
                for category, box, score in view[stem]:
                    indexed.setdefault(category, []).append((*xyxy(*box), score))
                evidence.append({category: np.asarray(items) for category, items in indexed.items()})
            records = []
            for category, box, score in original[entry.filename]:
                if category in rules:
                    score = score_box(category, box, score, rules[category], evidence)
                records.append(f'{category} ' + ' '.join(format(value, 'g') for value in (*box, score)) + '\r\n')
            archive.writestr(entry, ''.join(records).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, help='Checkout containing the official data and normalized checkpoint')
    parser.add_argument('legacy', type=Path, help='Local baseline-0.256 checkout with its original checkpoint')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    project, legacy, output = (path.resolve() for path in (args.project, args.legacy, args.output))
    sys.path.insert(0, str(project))
    from ultralytics import YOLO
    from predict_depthnorm_fusion import INPUT_CONFIDENCE, NMS_IOU

    visible = project / 'data/Test1000/visible'
    images = sorted(path for path in visible.iterdir() if path.is_file())
    if len(images) != 1000:
        raise ValueError('Expected 1000 official test images')
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(project / 'runs/rgbdt/rgbdt-depthnorm-50epoch/weights/best.pt'))
    views = [load_cached(output / f'test-{size}.json',
                         lambda: predict(model, images, size, NMS_IOU, INPUT_CONFIDENCE))
             for size in (1024, 1280)]
    views.append(load_cached(output / 'test-legacy.json',
                             lambda: legacy_predict(legacy, images, output / 'legacy-raw.json')))
    rebuild(views, output / 'resuls.zip')


if __name__ == '__main__':
    main()
