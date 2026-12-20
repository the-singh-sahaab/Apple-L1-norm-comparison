import os
import sys
from pathlib import Path
from tempfile import TemporaryFile

import torch
import yaml
import ultralytics
from ultralytics import YOLO


def main():
    job_dir = Path(__file__).resolve().parent
    project = Path(os.environ.get(
        "APPLE_PROJECT", "/mnt/vast-kisski/projects/kisski-qag/Rahul_L1_Appleleaf"
    ))
    output_root = Path(os.environ.get(
        "OUTPUT_DIR", "/user/rahul.neware/u34963/jupyterhub-gwdg/recon"
    )).expanduser().resolve()
    depth = float(os.environ.get("DEPTH", "1.0"))
    imgsz = int(os.environ.get("IMGSZ", "768"))
    batch = int(os.environ.get("BATCH", "8"))
    epochs = int(os.environ.get("EPOCHS", "100"))
    if not 0 < depth < float("inf"):
        raise SystemExit("DEPTH must be a positive, finite multiplier.")

    try:
        output_root.mkdir(exist_ok=True)
        with TemporaryFile(dir=output_root):
            pass
    except OSError as error:
        raise SystemExit(f"Cannot write YOLO outputs to {output_root}: {error.strerror}") from error
    print("Output directory:", output_root)

    splits = {"train": "train", "val": "valid", "test": "test"}
    preferred = Path(os.environ.get("DATASET_ROOT") or project / "Dataset").resolve()
    candidates = (preferred,) if os.environ.get("DATASET_ROOT") else (preferred, project)
    root = next(
        (p for p in candidates if all(
            (p / split / folder).is_dir()
            for split in splits.values() for folder in ("images", "labels")
        )),
        None,
    )
    if root is None:
        raise SystemExit(f"Cannot find all split images/labels folders under {candidates}")
    print("Dataset root:", root)
    data = {"path": str(root), "nc": 9, "names": [str(i) for i in range(9)]}
    for key, split in splits.items():
        images = root / split / "images"
        if not any((root / split / "labels").rglob("*.txt")):
            raise SystemExit(f"No YOLO .txt labels found for {key} under {root / split}")
        data[key] = str(images)
        print(f"{key}: {images}")
    data_yaml = job_dir / "apple_data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    if not torch.cuda.is_available():
        raise SystemExit(f"No CUDA GPU visible to {sys.executable} ({torch.__version__})")
    print("GPU:", torch.cuda.get_device_name(0))

    template = Path(ultralytics.__file__).parent / "cfg/models/v8/yolov8.yaml"
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config["nc"] = 9
    config["scales"]["l"][0] = depth
    model_yaml = job_dir / "apple-yolov8l.yaml"
    model_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    torch.manual_seed(0)
    weights = Path(os.environ.get("APPLE_WEIGHTS", project / "yolov8l.pt")).resolve()
    if not weights.is_file():
        raise SystemExit(f"Missing local pretrained checkpoint: {weights}")
    model = YOLO(str(model_yaml), task="detect").load(str(weights))
    model.train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
        device=0, workers=4, amp=True, cache=False, patience=20, seed=0,
        mosaic=1.0, mixup=0.0, degrees=5.0, translate=0.1, scale=0.5,
        fliplr=0.5, flipud=0.0, close_mosaic=10, save=True, plots=True,
        project=str(output_root), name=f"yolov8l-d{depth:g}-i{imgsz}",
    )

    run = Path(model.trainer.save_dir)
    best = run / "weights" / "best.pt"
    print("Run directory:", run)
    print("Best checkpoint:", best)
    print("Last checkpoint:", run / "weights" / "last.pt")
    best_model = YOLO(str(best))
    run_test = os.environ.get("RUN_TEST") == "1"
    if run_test:
        metrics = best_model.val(
            data=str(data_yaml), split="test", imgsz=imgsz, batch=batch,
            device=0, workers=4, project=str(run), name="test",
        )
        print(f"Test mAP50-95: {metrics.box.map:.4f}")

    prediction_split = "test" if run_test else "val"
    for _ in best_model.predict(
        source=data[prediction_split], imgsz=imgsz, device=0,
        save=True, stream=True, verbose=False,
        project=str(run), name=f"predictions_{prediction_split}",
    ):
        pass
    print("Annotated images:", best_model.predictor.save_dir)


if __name__ == "__main__":
    main()
