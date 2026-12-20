from pathlib import Path
from ultralytics import YOLO
import torch


def main():

    project = Path(
        "/mnt/vast-kisski/projects/kisski-qag/Rahul_apple_D"
    )

    dataset = (
        project
        / "runs/applediseases"
        / "yolo26_1u_acxze"
        / "apple_train_nmfuzbyb"
        / "data.yaml"
    )

    output = project / "runs/applediseases"

    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset YAML missing: {dataset}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", dataset)

    model = YOLO("yolo26l.pt")

    model.train(

        # Dataset
        data=str(dataset),
        single_cls=False,

        # Training
        epochs=100,
        imgsz=1024,
        batch=4,
        device=0,
        workers=4,

        # Optimizer
        optimizer="AdamW",
        lr0=0.0003,
        lrf=0.05,
        momentum=0.9,
        weight_decay=0.001,

        # Learning rate scheduling
        cos_lr=True,
        warmup_epochs=5,
        warmup_bias_lr=0.001,
        warmup_momentum=0.8,

        # Geometric augmentation
        degrees=15,
        translate=0.08,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.5,

        # Colour augmentation
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,

        # Image composition
        mosaic=0.3,
        close_mosaic=15,
        mixup=0.0,

        # Training control
        patience=15,
        amp=True,
        cache=False,
        save=True,
        save_period=10,
        plots=True,
        seed=42,
        deterministic=True,

        # Output
        project=str(output),
        name="YOLO26L_optimized_1024"
    )

    best_path = Path(model.trainer.best)

    best_model = YOLO(str(best_path))

    metrics = best_model.val(
        data=str(dataset),
        split="val",
        imgsz=1024,
        batch=4,
        device=0,
        plots=True,
        project=str(output),
        name="YOLO26L_optimized_1024_validation"
    )

    print("\nFINAL VALIDATION RESULTS")

    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    print("\nCLASS-WISE PERFORMANCE")

    for index, class_id in enumerate(
        metrics.box.ap_class_index
    ):
        precision, recall, ap50, ap = (
            metrics.box.class_result(index)
        )

        print(
            f"{best_model.names[int(class_id)]:6s} "
            f"P={precision:.4f} "
            f"R={recall:.4f} "
            f"AP50={ap50:.4f} "
            f"AP50-95={ap:.4f}"
        )


if __name__ == "__main__":
    main()
