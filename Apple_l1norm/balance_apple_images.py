"""Balance multi-class training image exposure using bounded integer optimization."""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import yaml

from check_apple_balance import ROOT, class_names, scan, totals


def balance(samples, nc, cap, seed):
    groups = defaultdict(list)
    for rel, counts in samples.items():
        if counts:
            groups[tuple(sorted(counts))].append(rel)
    if not groups:
        raise ValueError("No training objects found")
    patterns = list(groups)
    matrix = np.zeros((nc, len(groups)), dtype=int)
    for j, pattern in enumerate(patterns):
        matrix[list(pattern), j] = 1
    sizes = np.array([len(groups[p]) for p in patterns])
    original = matrix @ sizes
    target = int(original.max())
    # One variable per class combination: how many extra image entries to add.
    # Two slack variables per class measure distance above or below the target.
    upper = np.r_[sizes * (cap - 1), np.full(2 * nc, np.inf)]
    design = np.column_stack((matrix, np.eye(nc), -np.eye(nc)))
    gap = target - original
    costs = np.r_[np.full(len(groups), 0.5 / (1 + sum(sizes) * cap)), np.ones(2 * nc)]
    result = milp(costs, integrality=np.ones(len(costs)), bounds=Bounds(0, upper),
                  constraints=LinearConstraint(design, gap, gap),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(result.message)
    rng = random.Random(seed)
    weights = Counter(dict.fromkeys(samples, 1))
    for pattern, amount in zip(patterns, result.x):
        pool = groups[pattern]
        rng.shuffle(pool)
        full, remainder = divmod(round(amount), len(pool))
        for index, rel in enumerate(pool):
            weights[rel] += full + (index < remainder)
    return weights, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("Apple_16class_balanced"))
    parser.add_argument("--max-copies", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root, out = args.dataset.expanduser().resolve(), args.output.expanduser().resolve()
    if args.max_copies < 1 or out.exists() or out.is_relative_to(root):
        parser.error("Use a positive copy cap and a new output directory outside the dataset")
    names = class_names(root)
    samples = scan(root, "train", len(names))
    weights, target = balance(samples, len(names), args.max_copies, args.seed)
    before, _ = totals(samples, Counter(dict.fromkeys(samples, 1)))
    after, objects = totals(samples, weights)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for split in ("train","valid","test"):
            source = root / split
            if split == "valid" and not source.exists():
                source = root / "val"
            if not (source / "images").is_dir() or not (source / "labels").is_dir():
                raise ValueError(f"Missing split: {source}")
            (stage / split).symlink_to(source, target_is_directory=True)
        with (stage / "train.txt").open("w") as file:
            for rel, copies in weights.items():
                file.write((str(out / "train/images" / rel) + "\n") * copies)
        config = dict(path=str(out), train="train.txt", val="valid/images", test="test/images",
                      nc=len(names), names=names)
        (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        with (stage / "balance.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class","unique_images","target","effective_images","after_minus_target","effective_objects"])
            for i, name in enumerate(names):
                writer.writerow([name,before[i],target,after[i],after[i]-target,objects[i]])
        stage.rename(out)
    print((out / "balance.csv").read_text())
    print(f"{sum(weights.values())} training entries. Dataset: {out}")


if __name__ == "__main__":
    main()
