import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile


def extract_test_set(data_dir):
    target = data_dir / "Test1000"
    modalities = {"visible", "infrared", "depth"}
    with ZipFile(data_dir / "Test1000.zip") as archive:
        files = {}
        for item in archive.infolist():
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            if len(path.parts) != 2 or path.parts[0] not in modalities or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                raise ValueError(f"Unexpected archive item: {path}")
            if any(char in path.name for char in "\\:") or str(path).casefold() in files:
                raise ValueError(f"Invalid or duplicate archive item: {path}")
            files[str(path).casefold()] = (path, item)
        counts = Counter(path.parts[0] for path, _ in files.values())
        if counts != dict.fromkeys(modalities, 1000):
            raise ValueError(f"Unexpected image counts: {counts}")
        names = {folder: {path.name for path, _ in files.values() if path.parts[0] == folder} for folder in modalities}
        if len({frozenset(group) for group in names.values()}) != 1:
            raise ValueError("Modality filenames differ")
        total = sum(item.file_size for _, item in files.values())
        if shutil.disk_usage(data_dir).free < total + 128 * 1024**2:
            raise OSError("Insufficient disk space to extract Test1000")
        target.mkdir()
        for folder in modalities:
            (target / folder).mkdir()
        for index, (path, item) in enumerate(files.values(), 1):
            output = target.joinpath(*path.parts)
            with archive.open(item) as source, output.open("xb") as sink:
                shutil.copyfileobj(source, sink, 1024**2)
            if output.stat().st_size != item.file_size:
                raise OSError(f"Extracted file size mismatch: {output}")
            if index % 1000 == 0:
                print(f"Extracted {index}/3000 images", flush=True)


def write_submission(visible_dir, labels_dir, destination):
    expected = {image.stem + ".txt" for image in visible_dir.iterdir() if image.is_file()}
    labels = {path.name: path for path in labels_dir.glob("*.txt")}
    if len(expected) != 1000 or labels.keys() != expected:
        raise ValueError(f"Prediction file mismatch: {len(expected)} expected, {len(labels)} found")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(__file__).resolve().parent / "resuls-staged.zip"
    empty = boxes = 0
    with ZipFile(staged, "x", ZIP_DEFLATED) as output:
        for name, path in sorted(labels.items()):
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) > 100:
                raise ValueError(f"Too many detections: {name}")
            empty += not lines
            boxes += len(lines)
            for line in lines:
                category, x, y, w, h, confidence = map(float, line.split())
                if not (category.is_integer() and 0 <= category < 12):
                    raise ValueError(f"Invalid class in {name}: {line}")
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h, confidence)) or min(w, h) <= 0:
                    raise ValueError(f"Invalid prediction in {name}: {line}")
            output.write(path, arcname=name)
    with ZipFile(staged) as output:
        if set(output.namelist()) != expected or output.testzip() is not None:
            raise ValueError("Submission ZIP failed verification")
    staged.rename(destination)
    print(f"Verified {len(labels)} TXT files, {empty} empty, {boxes} detections: {destination}")


def predict_test_set(project, destination, confidence=0.25):
    os.chdir(project)
    sys.path.insert(0, str(project))
    from ultralytics import YOLO
    import test_yolo

    predict = YOLO.predict
    models = []

    def predict_with_limit(model, *args, **kwargs):
        kwargs["max_det"] = 100
        kwargs["conf"] = confidence
        models.append(model)
        return predict(model, *args, **kwargs)

    with patch.object(YOLO, "predict", predict_with_limit):
        test_yolo.main()
    labels_dir = Path(models[0].predictor.save_dir) / "labels"
    write_submission(project / "data/Test1000/visible", labels_dir, destination)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "extract":
        extract_test_set(Path(sys.argv[2]).resolve(strict=True))
    elif mode == "predict":
        predict_test_set(
            Path(sys.argv[2]).resolve(strict=True),
            Path(sys.argv[3]).resolve(),
            float(sys.argv[4]) if len(sys.argv) > 4 else 0.25,
        )
    else:
        raise SystemExit(f"Unknown mode: {mode}")
