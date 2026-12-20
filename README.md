# Apple-L1-norm-comparison

Comparative benchmark, sparse feature-selection pipeline, and Grad-CAM explainability suite for nine-class apple leaf disease recognition, centered on **`YOLOv8-L1norm`** (YOLOv8m multi-scale backbone + two-stage sparse Lasso & L1-regularized One-vs-Rest Logistic Regression).

> **Note:** All evaluation metrics reported below are taken directly from the verified held-out test-set outputs (`n = 400` images, 9 classes) stored in [`comparison-20261218-005523-512966/`](comparison-20261218-005523-512966/) and [`gradcam-yolov8-l1norm-20261220-010006-356834/`](gradcam-yolov8-l1norm-20261220-010006-356834/).

---

## Key Highlights

- **Primary Model (`YOLOv8-L1norm`):** Achieves **97.75% test accuracy** (95% Wilson CI: `[95.78%, 98.81%]`), **0.9737 macro-F1**, **0.9746 MCC**, **0.9989 macro ROC-AUC**, **0.9902 macro PR-AP**, and **100% coverage** on the held-out test set (`n = 400`).
- **Extreme Feature Sparsity:** Reduces **3,648** multi-scale backbone features (dual GAP/GMP pooling across YOLOv8m layers `{1, 3, 5, 7, 9}`) to **342** Lasso-selected features (**0.12 MiB** serialized classifier head).
- **Lowest Tail Latency:** **19.14 ms** mean end-to-end GPU latency (**24.93 ms** p95 — best among all 10 evaluated models; **52.25 img/s**; **170.15 MiB** peak VRAM).
- **Unified 10-Model Benchmark:** Compares `YOLOv8-L1norm` against detector baselines, YOLOv8l hybrid heads (`LogReg`, `SVM`, `L1+SVM`, `PCA+LogReg`), and four fine-tuned end-to-end CNNs (`MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-50`, `VGG-16`).
- **Dual Grad-CAM Explainability:**
  - **Multi-scale exact autograd Grad-CAM + deletion faithfulness** (`generate_gradcam_yolov8_l1norm.py`, `draft_figures/fig12–fig14`, `gradcam_faithfulness_metrics.json`).
  - **Held-out test-set Layer 9 (SPPF) Grad-CAM** across all 9 classes (`gradcam-yolov8-l1norm-20261220-010006-356834/`, **9/9 correct**, mean confidence **93.79%**, range **84.5%–98.0%**).

---

## Classification Leaderboard (Held-Out Test Set, `n = 400`)

Source: [`comparison-20261218-005523-512966/classification_leaderboard.csv`](comparison-20261218-005523-512966/classification_leaderboard.csv)

| Rank | Model | Type | Input (px) | Params (M) | Accuracy | Macro-F1 | MCC | ROC-AUC | PR-AP | Coverage | Mean ms | p95 ms |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`YOLOv8-L1norm`** *(Proposed)* | `image_hybrid` | 640 | 25.86 | **97.75%** | **0.9737** | **0.9746** | **0.9989** | **0.9902** | 100.0% | 19.14 | **24.93** |
| 2 | `yolov8l-l1-svm` | `image_hybrid` | 768 | 43.64 | 96.75% | 0.9629 | 0.9634 | 0.9976 | 0.9838 | 100.0% | 34.85 | 38.30 |
| 3 | `yolov8l-d1-i768-4` | `detector` | 768 | 43.64 | 96.50% | 0.9730 | 0.9610 | 0.9854 | 0.9654 | 98.0% | 29.16 | 32.21 |
| 4 | `yolov8l-svm` | `image_hybrid` | 768 | 43.64 | 96.50% | 0.9599 | 0.9605 | 0.9962 | 0.9808 | 100.0% | 42.10 | 45.43 |
| 5 | `yolov8l-pca-logreg` | `image_hybrid` | 768 | 43.64 | 96.25% | 0.9575 | 0.9577 | 0.9981 | 0.9841 | 100.0% | 32.52 | 36.03 |
| 6 | `yolov8l-logreg` | `box_hybrid` | 768 | 43.64 | 95.75% | 0.9648 | 0.9525 | 0.9779 | 0.9527 | 98.0% | 25.63 | 32.64 |
| 7 | `mobilenetv3-large` | CNN | 224 | 4.21 | 95.75% | 0.9548 | 0.9520 | 0.9980 | 0.9860 | 100.0% | 17.34 | 43.27 |
| 8 | `efficientnet-b0` | CNN | 224 | 4.02 | 95.75% | 0.9539 | 0.9521 | 0.9974 | 0.9791 | 100.0% | 22.20 | 49.88 |
| 9 | `resnet50` | CNN | 224 | 23.53 | 95.25% | 0.9481 | 0.9466 | 0.9962 | 0.9757 | 100.0% | **13.95** | 31.95 |
| 10 | `vgg16` | CNN | 224 | 134.30 | 94.25% | 0.9405 | 0.9352 | 0.9962 | 0.9778 | 100.0% | 14.33 | 31.88 |

### Object-Detection Leaderboard (Separate from Classification)

Source: [`comparison-20261218-005523-512966/detection_leaderboard.csv`](comparison-20261218-005523-512966/detection_leaderboard.csv)

| Model | mAP@0.5 | mAP@0.5:0.95 | mAP@0.75 | mAR@100 |
| :--- | :---: | :---: | :---: | :---: |
| `yolov8l-d1-i768-4` | **0.8825** | 0.6346 | **0.7400** | 0.7176 |
| `yolov8l-logreg` | 0.8695 | **0.6445** | 0.7396 | **0.7269** |

---

## Grad-CAM Explainability Summary

| Artifact | Split & Layer | Key Result |
| :--- | :--- | :--- |
| [`draft_figures/fig12_gradcam_9classes_grid.png`](draft_figures/fig12_gradcam_9classes_grid.png) | Validation (cropped), `L5 / L9 / Fused` | 9/9 correct (`p = 0.908–0.988`); multi-scale localization across all 9 classes |
| [`draft_figures/fig13_gradcam_error_diagnosis.png`](draft_figures/fig13_gradcam_error_diagnosis.png) | Validation (cropped), Contrastive | `Runner-up − True` spatial comparison on 3 ambiguous boundary cases |
| [`draft_figures/fig14_gradcam_faithfulness_and_layer_energy.png`](draft_figures/fig14_gradcam_faithfulness_and_layer_energy.png) | Validation, Deletion (`0–80%`) | `L5` AUC **0.4028** (`−55.1% @20%`), `Fused` **0.4241** (`−49.5% @20%`) vs. Random **0.4882** (`−28.5% @20%`) |
| [`gradcam-yolov8-l1norm-20261220-010006-356834/`](gradcam-yolov8-l1norm-20261220-010006-356834/) | **Held-out Test**, `Layer 9 (SPPF)` | **9/9 correct** (`84.5%–98.0%`, mean **93.79%**), positive spatial contrast on all samples |

---

## Repository Structure

```text
Apple-L1-norm-comparison/
├── Yolov8.py                                    # YOLOv8 training script
├── generate_gradcam_yolov8_l1norm.py            # Reproducible multi-scale Grad-CAM & deletion faithfulness script
├── yolov8-l1norm-20261211-002330-396249/        # Proposed model features (.npz), sparse heads (.joblib), metrics & predictions
├── yolov8l-d1-i768-4/                           # YOLOv8l detector evaluation artifacts
├── yolov8l-l1-svm-20261211-045334-877199/       # YOLOv8l + L1 + SVM hybrid run
├── yolov8l-svm-20261211-052617-730425/          # YOLOv8l + SVM hybrid run
├── yolov8l-pca-logreg-20261211-050926-197059/   # YOLOv8l + PCA + LogReg hybrid run
├── yolov8l-logreg-20261211-044157-321342/       # YOLOv8l box-hybrid LogReg run
├── mobilenetv3-large-20261213-192455-829972/    # MobileNetV3-Large CNN baseline outputs
├── efficientnet-b0-20261213-191512-477349/      # EfficientNet-B0 CNN baseline outputs
├── resnet50-20261213-184845-099826/             # ResNet-50 CNN baseline outputs
├── vgg16-20261213-190823-707259/                # VGG-16 CNN baseline outputs
├── comparison-20261218-005523-512966/           # Unified 10-model leaderboards, curves, training histories & plots
├── gradcam-yolov8-l1norm-20261220-010006-356834/# Held-out test-set Layer 9 Grad-CAM PNGs & gradcam_summary.csv
├── draft_figures/                               # Publication-ready comparative & explainability figures (fig01–fig14)
├── Apple_l1norm/                                # YOLO26 exploratory scripts & class balance audit
└── runs/                                        # Additional training/evaluation visual outputs
```

### Nine Target Classes

`Alternaria leaf spot` · `Brown spot` · `Frogeye leaf spot` · `Grey spot` · `Healthy` · `Mosaic` · `Powdery mildew` · `Rust` · `Scab`

Dataset source (Roboflow): `hybrid-8qcv7/apple-leaf-5rlik-1zwvv` (v1, CC BY 4.0; `N = 4,006` images split `2,804 / 802 / 400`).

---

## Running Grad-CAM Locally

```bash
python generate_gradcam_yolov8_l1norm.py --image-dir <path/to/unannotated/images>
```

> **Note on Excluded Large Files:** Per GitHub size limits (`100 MB` hard blob limit), PyTorch/YOLO checkpoint weights (`*.pt`, ~1.67 GB total including two 512 MB VGG-16 files) and the raw `Apple_l1norm/AppleDiseases Symptom Regions.v1i.yolo26.zip` archive (617.76 MB) are excluded via `.gitignore`. They can be distributed separately via GitHub Releases or Zenodo/institutional storage. Draft documents (`*.docx`), extra markdown notes (`*.md` other than this `README.md`), YAML/YML configs, notebooks (`*.ipynb`), checkpoints (`.ipynb_checkpoints/`), and `.venv/` are likewise excluded.
