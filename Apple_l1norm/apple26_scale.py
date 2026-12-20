"""Run from Rahul_apple_D after activating the handoff environment.
Default: audit the prepared cap-7 list. --sampling uniform uses the saved 640 list.
--export saves a new dataset. --train trains at --size with or without export.
No test split is used. Requires Pillow and PyYAML, plus the original environment for training.
"""
import argparse, csv, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import yaml
from PIL import Image

NAMES = "ABT ALB ALM AMV AS ASB CNK ERM FB GAA MLB PM RR SBFS SS WAA".split()
RUN = Path("/mnt/vast-kisski/projects/kisski-qag/Rahul_apple_D/runs/applediseases/yolo26_1u_acxze")

def boxes(label):
    for line, row in enumerate(label.read_text().splitlines(), 1):
        if not row.strip():
            continue
        try:
            c, x, y, w, h = map(float, row.split())
            if not (c in range(16) and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError:
            raise ValueError(f"Invalid prepared detection row {label}:{line} {row}") from None
        yield int(c), w, h

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--sampling", choices=["cap7","uniform"], default="cap7")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--train", action="store_true")
    a = parser.parse_args()
    if a.size < 32 or a.size % 32 or (a.batch is not None and a.batch < 1):
        parser.error("Use a positive multiple of 32 for size and a positive batch.")
    run = a.run.resolve()
    u832 = run / "apple_train_u3wpdocj"
    for path in (u832/"fit/results.csv", u832/"validation.csv"):
        if path.is_file():
            rows = path.read_text().splitlines()
            print(path, *([rows[0],rows[-1]] if rows and path.name=="results.csv" else rows), sep="\n")
        else:
            print("Unavailable:", path)
    source = run if a.sampling=="cap7" else run/"apple_train_nmfuzbyb"
    data = yaml.safe_load((source/"data.yaml").read_text())
    names = data["names"]
    if isinstance(names,dict):
        names = [names.get(i,names.get(str(i))) for i in range(len(names))]
    if names != NAMES:
        raise ValueError(f"Unexpected class mapping {names}")
    root = Path(data["path"])
    val = root/data["val"]
    if not root.is_absolute() or val.name!="images" or val.parent.name not in ("val","valid"):
        raise ValueError("Expected the prepared handoff dataset with an absolute root and val/images or valid/images")
    paths = [root/s.strip() for s in (root/data["train"]).read_text().splitlines() if s.strip()]
    unique = Counter(paths)
    valid = sorted(p for p in val.rglob("*") if p.is_file() and p.suffix.lower() in
                   ".jpg .jpeg .png .bmp .webp .tif .tiff .mpo .avif .dng .heic .pfm".split())
    if not unique or not valid:
        raise ValueError("Empty split")
    out = Path(tempfile.mkdtemp(prefix=f"apple_scale_{a.sampling}_{a.size}_",dir=run))
    print("Output",out,flush=True)
    target = out/"dataset"
    mapping = {}
    stats = defaultdict(list)
    sizes = sorted({640,832,a.size})
    for split, files, folder in [("train",unique,root/"train/images"),("val",valid,val)]:
        counts = Counter()
        for p in files:
            rel = p.relative_to(folder)
            if ".." in rel.parts:
                raise ValueError(p)
            lab = folder.parent/"labels"/rel.with_suffix(".txt")
            objects = list(boxes(lab))
            counts["objects"] += len(objects)
            counts["backgrounds"] += not objects
            counts["multiclass"] += len({b[0] for b in objects})>1
            with Image.open(p) as im:
                w,h = im.size
                if im.getexif().get(274,1) != 1:
                    raise ValueError(f"Check EXIF orientation against labels before processing {p}")
                counts["below_target"] += max(w,h)<a.size
                for size in sizes:
                    factor = size/max(w,h)
                    for c,bw,bh in objects:
                        stats[split,c,size].append(min(bw*w,bh*h)*factor)
                if split=="train" and a.export:
                    dest = target/"train/images"/rel.with_suffix(".png")
                    label = target/"train/labels"/rel.with_suffix(".txt")
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    label.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():
                        raise ValueError(f"Duplicate stem {dest}")
                    # Never shrink higher-resolution originals. No crop or padding.
                    factor = max(1,a.size/max(w,h))
                    dims = tuple(max(1,round(v*factor)) for v in (w,h))
                    rgb = im.convert("RGB")
                    if dims != im.size:
                        rgb = rgb.resize(dims, Image.Resampling.LANCZOS)
                    rgb.save(dest,compress_level=2)
                    label.write_bytes(lab.read_bytes())
                    mapping[p] = dest
            if len(mapping) and split=="train" and len(mapping)%1000==0:
                print("Saved",len(mapping),flush=True)
        print(split,len(files),"distinct paths",dict(counts))
    print("Training entries including repeats",len(paths))
    with (out/"box_sizes.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","class","input","objects","median_short_px","pct_short_lt8","pct_short_lt16"])
        for (split,c,size), values in sorted(stats.items()):
            row = [split,NAMES[c],size,len(values),round(median(values),2),
                   *[round(100*sum(v<t for v in values)/len(values),2) for t in (8,16)]]
            writer.writerow(row)
            if split=="val" and NAMES[c] in ("ERM","ABT","AMV","GAA","SS","RR"):
                print(*row)
    if a.export or a.train:
        if a.export:
            paths = [mapping[p] for p in paths]
        else:
            (target/"train").mkdir(parents=True)
            for sub in ("images","labels"):
                (target/"train"/sub).symlink_to(root/"train"/sub,target_is_directory=True)
            paths = [target/p.relative_to(root) for p in paths]
        (target/"val").mkdir(parents=True)
        for sub in ("images","labels"):
            (target/"val"/sub).symlink_to(val.parent/sub,target_is_directory=True)
        (target/"train.txt").write_text("".join(f"{p}\n" for p in paths))
        trial = out/"data.yaml"
        trial.write_text(yaml.safe_dump(dict(path=str(target),train="train.txt",val="val/images",names=NAMES)))
        print("Dataset",trial,flush=True)
    if a.train:
        from ultralytics import YOLO
        from tune_apple26l import evaluate
        cfg = yaml.safe_load((source/("train" if a.sampling=="cap7" else "fit")/"args.yaml").read_text())
        if Path(cfg["model"]).name!="yolo26l.pt" or cfg.get("single_cls"):
            raise ValueError("Expected multiclass YOLO26L")
        keys = """epochs batch optimizer lr0 lrf cos_lr patience warmup_epochs warmup_bias_lr
        warmup_momentum momentum weight_decay nbs amp seed deterministic mosaic close_mosaic mixup
        hsv_h hsv_s hsv_v degrees scale translate fliplr flipud shear perspective box cls dfl cache single_cls""".split()
        recipe = {k:cfg[k] for k in keys if k in cfg}
        if a.batch:
            recipe["batch"]=a.batch
        common = dict(project=str(out),device=0,workers=cfg["workers"],plots=True)
        model = YOLO(cfg["model"],task="detect")
        def verify(trainer):
            if Counter(trainer.train_loader.dataset.im_files)!=Counter(map(str,paths)):
                raise RuntimeError("Training manifest changed during loading. Inspect scan warnings.")
        model.add_callback("on_train_start",verify)
        model.train(data=str(trial),imgsz=a.size,name="fit",**common,**recipe)
        evaluate(out/"fit/weights/best.pt",trial,NAMES,out,sizes,dict(common,batch=4))

if __name__=="__main__":
    main()
