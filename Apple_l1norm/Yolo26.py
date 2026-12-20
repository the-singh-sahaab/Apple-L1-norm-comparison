"""Fine-tune a YOLO26 detector on multi-object Apple_16class annotations."""

import argparse
import math
from pathlib import Path
from tempfile import mkdtemp


CLASS_NAMES = [
    "ABT", "ALB", "ALM", "AMV", "AS", "ASB", "CNK", "ERM",
    "FB", "GAA", "MLB", "PM", "RR", "SBFS", "SS", "WAA",
]
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("/mnt/vast-kisski/projects/kisski-qag/Rahul_apple_D/Apple_16class_balanced_cap7"), help="Folder containing train, valid and test"
    )
    parser.add_argument("--weights", default="yolo26l.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.0009)
    parser.add_argument("--device", default="0", help="CUDA device index or 'cpu'")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("runs/applediseases"))
    parser.add_argument("--skip-test", action="store_true", help="Use while tuning on validation")
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) < 1 or args.workers < 0:
        parser.error("epochs, imgsz and batch must be positive, and workers must be nonnegative")
    if not math.isfinite(args.lr0) or args.lr0 <= 0:
        parser.error("lr0 must be finite and positive")
    return args


def detection_rows(label, nc):
    rows = []
    classes = set()
    lines = label.read_text().splitlines() if label.exists() else []
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            cid, *coords = map(float, line.split())
            if not cid.is_integer() or not 0 <= cid < nc:
                raise ValueError(f"class ID must be in 0..{nc - 1}")
            if not all(0 <= v <= 1 for v in coords):
                raise ValueError("coordinates must be normalized")
            if len(coords) == 4:
                x, y, w, h = coords
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs, ys = coords[::2], coords[1::2]
                x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            else:
                raise ValueError("expected a box or polygon")
            if w <= 0 or h <= 0:
                raise ValueError("zero-area object")
        except ValueError as exc:
            raise ValueError(f"{label}:{line_no}: {exc}") from exc
        rows.append(f"{int(cid)} {x} {y} {w} {h}\n")
        classes.add(int(cid))
    return rows, classes


def prepare(root, run, skip_test):
    import yaml

    names = CLASS_NAMES
    source_yaml = root / "data.yaml"
    if source_yaml.is_file():
        names = yaml.safe_load(source_yaml.read_text())["names"]
        if isinstance(names, dict):
            names = [names.get(i, names.get(str(i))) for i in range(len(names))]
        if len(names) != 16 or set(names) != set(CLASS_NAMES):
            raise ValueError(f"Expected the 16 retained disease names in {source_yaml}")
    config = {"path": str(run), "names": names, "nc": len(names)}
    for split, folder in SPLIT_DIRS.items():
        if split == "test" and skip_test:
            continue
        if split == "val" and not (root / folder).is_dir():
            folder = "val"
        src = root / folder / "images"
        labels = root / folder / "labels"
        if not src.is_dir() or not labels.is_dir():
            raise ValueError(f"Expected images and labels in {src.parent}")
        images = {}
        boxes = mixed = 0
        for image in sorted(src.rglob("*")):
            if image.suffix.lower() not in {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff",".mpo",".avif",".dng",".heic",".pfm"} or not image.is_file():
                continue
            rel = image.relative_to(src)
            target = run / folder / "images" / rel
            annotation = run / folder / "labels" / rel.with_suffix(".txt")
            rows, classes = detection_rows(labels / rel.with_suffix(".txt"), len(names))
            target.parent.mkdir(parents=True, exist_ok=True)
            annotation.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(image)
            annotation.write_text("".join(rows))
            images[rel] = target
            boxes += len(rows)
            mixed += len(classes) > 1
        if not images or not boxes:
            raise ValueError(f"No images or annotated objects in {src.parent}")
        print(f"{split}: {len(images)} images, {boxes} objects, {mixed} images with multiple classes")
        config[split] = f"{folder}/images"
        if split == "train" and (root / "train.txt").is_file():
            entries = []
            for line in (root / "train.txt").read_text().splitlines():
                if not line.strip():
                    continue
                path = Path(line.strip())
                # Match the split-relative suffix even if the dataset root was renamed.
                parts = path.parts
                indices = [i for i in range(len(parts)-1) if parts[i:i+2] == ("train", "images")]
                rel = Path(*parts[indices[-1]+2:]) if indices else path
                if rel not in images:
                    raise ValueError(f"Unknown training image in train.txt: {path}")
                entries.append(str(images[rel]))
            if not entries:
                raise ValueError("Empty train.txt")
            (run / "train.txt").write_text("\n".join(entries) + "\n")
            config["train"] = "train.txt"
            print(f"Using {len(entries)} training entries including repeats")
    return config


def main():
    args = parse_args()
    root = args.dataset.expanduser().resolve()

    import yaml
    from ultralytics import YOLO

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="yolo26_", dir=output))
    prepared = run / "dataset"
    config = prepare(root, prepared, args.skip_test)
    data_yaml = run / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    model = YOLO(args.weights, task="detect")
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        single_cls=False,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.1,
        cos_lr=True,
        warmup_epochs=3,
        patience=20,
        amp=True,
        cache=False,
        save=True,
        plots=True,
        seed=42,
        project=str(run),
        name="train",
    )
    best_path = run / "train" / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Training finished without the expected checkpoint: {best_path}")
    print(f"Best checkpoint: {best_path}")

    best_model = YOLO(str(best_path), task="detect")
    splits = ("val",) if args.skip_test else ("val", "test")
    for split in splits:
        metrics = best_model.val(
            data=str(data_yaml),
            split=split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            plots=True,
            project=str(run),
            name=split,
        )
        print(f"{split} mAP50={metrics.box.map50:.4f}, mAP50–95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
