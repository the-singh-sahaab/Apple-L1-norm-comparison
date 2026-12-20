"""Audit a prepared Apple16 run, evaluate best.pt, or train with less repetition."""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import yaml


def select_run(folder):
    if folder:
        folder = folder.expanduser().resolve()
        return folder / "train" if (folder / "train/args.yaml").exists() else folder
    runs = []
    for path in Path("runs/applediseases").glob("yolo26_*/train/args.yaml"):
        cfg = yaml.safe_load(path.read_text())
        if Path(cfg["model"]).name == "yolo26l.pt" and (path.parent / "results.csv").exists():
            runs.append(path.parent.resolve())
    if not runs:
        raise SystemExit("Pass --run pointing to the training directory containing args.yaml")
    return max(runs, key=lambda p: (p / "results.csv").stat().st_mtime)


def history(folder):
    with (folder / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    for key in ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
        values = [(r["epoch"], float(r[key])) for r in rows if r.get(key)]
        if not values:
            continue
        epoch, best = max(values, key=lambda item: item[1])
        print(f"{key} latest {values[-1][1]:.2%}, best {best:.2%} at epoch {epoch}")
        scores = [value for _, value in values]
        if len(scores) >= 20:
            change = mean(scores[-10:]) - mean(scores[-20:-10])
            print(f"Last 10 vs preceding 10 epochs: {change * 100:+.2f} percentage points")


def audit(data, names, output, seed):
    root = Path(data["path"])
    manifest = root / data["train"]
    if not manifest.is_file():
        raise SystemExit(f"Expected the prepared training list at {manifest}. Verify the cap-7 run.")
    current = Counter(Path(line.strip()) for line in manifest.read_text().splitlines() if line.strip())
    if not current:
        raise SystemExit("Empty training list")
    # Keep every selected file, flatten the repeats and preserve the epoch length.
    cycles, remainder = divmod(current.total(), len(current))
    files = sorted(current)
    rng = random.Random(seed)
    uniform = Counter(dict.fromkeys(files, cycles))
    uniform.update(rng.sample(files, remainder))
    counts = [Counter() for _ in names]
    missing = 0
    for image, copies in current.items():
        relative = image.relative_to(root / "train/images")
        label = root / "train/labels" / relative.with_suffix(".txt")
        if not image.is_file() or not label.is_file():
            raise SystemExit(f"Missing prepared pair: {image}, {label}")
        lines = label.read_text().splitlines()
        instances = Counter(int(row.split()[0]) for row in lines if row.strip())
        if not instances:
            missing += 1
        for cid, n in instances.items():
            counts[cid].update(files=1, objects=n, current_images=copies,
                               current_objects=copies*n, trial_images=uniform[image],
                               trial_objects=uniform[image]*n)
    print(f"{len(files)} distinct paths, {current.total()} entries, {missing} empty labels")
    keys = "files objects current_images current_objects trial_images trial_objects".split()
    with (output / "exposure.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *keys])
        for name, row in zip(names, counts):
            writer.writerow([name, *(row[k] for k in keys)])
            print(f"{name:5} images {row['current_images']} -> {row['trial_images']}, "
                  f"objects {row['current_objects']} -> {row['trial_objects']}")
    return uniform


def evaluate(checkpoint, data, names, output, sizes, common):
    from ultralytics import YOLO
    model = YOLO(str(checkpoint), task="detect")
    if [model.names[i] for i in range(len(model.names))] != names:
        raise ValueError("Checkpoint and dataset class order differ")
    with (output / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["size", "class", "precision", "recall", "AP50", "AP50_95"])
        for size in sizes:
            box = model.val(data=str(data), split="val", imgsz=size,
                            name=f"val_{size}", **common).box
            writer.writerow([size, "all", box.mp, box.mr, box.map50, box.map])
            print(f"{size}px mAP50 {box.map50:.2%}, mAP50-95 {box.map:.2%}")
            scores = {int(cid): box.class_result(i) for i, cid in enumerate(box.ap_class_index)}
            for cid in sorted(range(len(names)), key=lambda i: scores.get(i, (0,0,-1,0))[2]):
                result = scores.get(cid)
                if result is None:
                    writer.writerow([size, names[cid], "", "", "", ""])
                else:
                    writer.writerow([size, names[cid], *result])
                    print(f"{names[cid]:5} AP50 {result[2]:.2%}, recall {result[1]:.2%}")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "evaluate", "train"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--size", type=int, default=832, help="Second validation resolution")
    parser.add_argument("--sampling", choices=["uniform", "original"], default="uniform")
    parser.add_argument("--train-size", type=int, help="Override the original training resolution")
    parser.add_argument("--val-batch", type=int, default=4)
    args = parser.parse_args()
    folder = select_run(args.run)
    print("Selected run:", folder, flush=True)
    cfg = yaml.safe_load((folder / "args.yaml").read_text())
    source = Path(cfg["data"]).resolve()
    data = yaml.safe_load(source.read_text())
    names = data["names"]
    if isinstance(names, dict):
        names = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if len(names) != 16 or "RR" not in names or Path(cfg["model"]).name != "yolo26l.pt":
        parser.error("Select the 16-class YOLO26l run")
    history(folder)
    output = Path(mkdtemp(prefix=f"apple_{args.action}_", dir=folder.parent))
    print("Output:", output, flush=True)
    uniform = audit(data, names, output, cfg["seed"])
    if args.action == "audit":
        return
    size = int(cfg["imgsz"])
    common = dict(project=str(output), device=args.device, workers=cfg["workers"], plots=True)
    if args.action == "evaluate":
        sizes = list(dict.fromkeys([size, args.size]))
        evaluate(folder / "weights/best.pt", source, names, output, sizes,
                 dict(common, batch=args.val_batch))
        return

    from ultralytics import YOLO
    # Link the prepared splits into a fresh root to keep label caches independent.
    root = Path(data["path"])
    for split in ("train", "valid", "val"):
        if (root / split).is_dir():
            (output / "dataset" / split).mkdir(parents=True)
            for sub in ("images", "labels"):
                (output / "dataset" / split / sub).symlink_to(root / split / sub, target_is_directory=True)
    trial_root = output / "dataset"
    paths = [str(trial_root / path.relative_to(root)) for path in uniform.elements()]
    if args.sampling == "original":
        original = (root / data["train"]).read_text().splitlines()
        paths = [str(trial_root / Path(line.strip()).relative_to(root)) for line in original if line.strip()]
    (trial_root / "train.txt").write_text("\n".join(paths) + "\n")
    trial = output / "data.yaml"
    data.update(path=str(trial_root), train="train.txt")
    data.pop("test", None)
    trial.write_text(yaml.safe_dump(data, sort_keys=False))
    model = YOLO(cfg["model"], task="detect")

    def verify_loader(trainer):
        actual = Counter(trainer.train_loader.dataset.im_files)
        if actual != Counter(paths):
            raise RuntimeError(f"Loader differs from requested training list: {actual.total()} vs {len(paths)}. Check scan warnings.")
        print(f"Verified {len(paths)} training entries")

    model.add_callback("on_train_start", verify_loader)
    keys = """epochs imgsz batch optimizer lr0 lrf cos_lr patience warmup_epochs
              warmup_bias_lr warmup_momentum momentum weight_decay nbs amp seed deterministic
              mosaic close_mosaic mixup hsv_h hsv_s hsv_v degrees scale translate fliplr
              flipud shear perspective box cls dfl cache single_cls""".split()
    recipe = {key: cfg[key] for key in keys if key in cfg}
    if args.train_size:
        recipe["imgsz"] = args.train_size
    model.train(data=str(trial), name="fit", **recipe, **common)
    history(output / "fit")
    evaluate(output / "fit/weights/best.pt", trial, names, output, list(dict.fromkeys([size, args.size])),
             dict(common, batch=args.val_batch))


if __name__ == "__main__":
    main()
