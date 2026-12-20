"""Audit image-level class coverage and instance counts in a YOLO Apple dataset."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path("/mnt/vast-kisski/projects/kisski-qag/Rahul_apple_D/Apple_16class")
NAMES = "ABT ALB ALM AMV AS ASB CNK ERM FB GAA MLB PM RR SBFS SS WAA".split()
EXT = set("jpg jpeg png bmp webp tif tiff mpo avif dng heic pfm".split())


def class_names(root):
    cfg = root / "data.yaml"
    if not cfg.exists():
        return NAMES
    names = yaml.safe_load(cfg.read_text())["names"]
    if isinstance(names, dict):
        names = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if len(names) != 16 or set(names) != set(NAMES):
        raise ValueError(f"Expected the retained 16 Apple classes in {cfg}")
    return names


def scan(root, split, nc):
    folder = root / split
    if split == "valid" and not folder.exists():
        folder = root / "val"
    images, labels = folder / "images", folder / "labels"
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"Missing images/ or labels/ in {folder}")
    samples = {}
    missing = 0
    for image in sorted(images.rglob("*")):
        if image.suffix.lower()[1:] not in EXT or not image.is_file():
            continue
        rel = image.relative_to(images)
        label = labels / rel.with_suffix(".txt")
        counts = Counter()
        if label.exists():
            for n, line in enumerate(label.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    cid, *points = map(float, line.split())
                    if not cid.is_integer() or not 0 <= cid < nc:
                        raise ValueError("invalid class ID")
                    if len(points) != 4 and (len(points) < 6 or len(points) % 2):
                        raise ValueError("expected a box or polygon")
                    if not all(0 <= p <= 1 for p in points):
                        raise ValueError("invalid normalized coordinates")
                except ValueError as exc:
                    raise ValueError(f"{label}:{n}: {exc}") from exc
                counts[int(cid)] += 1
        else:
            missing += 1
        samples[rel] = counts
    if not samples:
        raise ValueError(f"No images in {images}")
    print(f"{split}: {len(samples)} image files, {missing} missing label files treated as background")
    return samples


def current_weights(root, samples):
    manifest = root / "train.txt"
    if not manifest.exists():
        return Counter(dict.fromkeys(samples, 1))
    weights = Counter()
    for entry in manifest.read_text().splitlines():
        if not entry.strip():
            continue
        parts = Path(entry.strip()).parts
        offsets = [i for i in range(len(parts)-1) if parts[i:i+2] == ("train", "images")]
        rel = Path(*parts[offsets[-1]+2:]) if offsets else Path(*parts)
        if rel not in samples:
            raise ValueError(f"{manifest}: unknown image {entry}")
        weights[rel] += 1
    if not weights:
        raise ValueError(f"Empty manifest: {manifest}")
    return weights


def totals(samples, weights):
    images, objects = Counter(), Counter()
    for rel, counts in samples.items():
        for cid, count in counts.items():
            images[cid] += weights[rel]
            objects[cid] += weights[rel] * count
    return images, objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--csv", type=Path, default=Path("apple_class_audit.csv"))
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    names = class_names(root)
    with args.csv.open("w", newline="") as out:
        report = csv.writer(out)
        keys = ["split","class","unique_images","objects","effective_images","effective_objects"]
        report.writerow(keys)
        print(*keys, sep="\t")
        for split in ("train", "valid", "test"):
            samples = scan(root, split, len(names))
            once = Counter(dict.fromkeys(samples, 1))
            weights = current_weights(root, samples) if split == "train" else once
            physical = totals(samples, once)
            effective = totals(samples, weights)
            for i, name in enumerate(names):
                row = [split, name, *(column[i] for column in (*physical, *effective))]
                report.writerow(row)
                print(*row, sep="\t")


if __name__ == "__main__":
    main()
