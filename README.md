# Apple-L1-norm-comparison

Research repository for nine-class apple leaf disease recognition comparing **`YOLOv8-L1norm`** (YOLOv8m multi-scale backbone + two-stage sparse Lasso & L1-regularized One-vs-Rest Logistic Regression) against detector baselines, YOLOv8l hybrid heads, and four fine-tuned CNNs, together with dual Grad-CAM explainability analyses.

> **Evaluation Basis:** All metrics below are taken directly from verified held-out test-set outputs (`n = 400` images, 9 classes) stored in [`results/benchmark_comparison/`](results/benchmark_comparison/) and [`explainability/gradcam_test_set/`](explainability/gradcam_test_set/).

---

## Key Highlights

- **Proposed Model (`yolov8m_l1norm`):** **97.75% test accuracy** (95% Wilson CI: `[95.78%, 98.81%]`), **0.9737 macro-F1**, **0.9746 MCC**, **0.9989 macro ROC-AUC**, **0.9902 macro PR-AP**, and **100% coverage** on `n = 400` held-out test images.
- **Extreme Feature Sparsity:** Reduces **3,648** multi-scale backbone features (dual GAP/GMP pooling over YOLOv8m layers `{1, 3, 5, 7, 9}`) to **342** Lasso-selected features (**0.12 MiB** serialized classifier head).
- **Best Tail Latency:** **19.14 ms** mean end-to-end GPU latency (**24.93 ms** p95 — lowest of all 10 models; **52.25 img/s**; **170.15 MiB** peak VRAM).
- **Dual Grad-CAM Explainability:**
  - **Held-out test set (`Layer 9 SPPF`):** [`explainability/gradcam_test_set/`](explainability/gradcam_test_set/) — **9/9 correct** (`84.5%–98.0%`, mean **93.79%**), positive spatial contrast on all 9 classes.
  - **Multi-scale deletion faithfulness (`L5 / L7 / L9 / Fused`):** [`src/explainability/generate_gradcam.py`](src/explainability/generate_gradcam.py) & [`figures/`](figures/) — `L5` AUC **0.4028** (`−55.1% @20%`), `Fused` **0.4241** (`−49.5% @20%`) vs. Random **0.4882** (`−28.5% @20%`).

---

## Repository Structure

```text
Apple-L1-norm-comparison/
├── README.md
├── .gitignore
│
├── src/                                           # Source code organized by pipeline stage
│   ├── training/
│   │   └── train_yolov8_detector.py               # YOLOv8 detector training pipeline
│   ├── explainability/
│   │   └── generate_gradcam.py                    # Multi-scale exact autograd Grad-CAM & deletion faithfulness
│   └── exploratory_yolo26/                        # Exploratory YOLO26 balancing, scaling & tuning scripts
│       ├── train_yolo26.py
│       ├── train_yolo26_optimized.py
│       ├── scale_yolo26.py
│       ├── tune_yolo26l.py
│       ├── balance_dataset_images.py
│       └── check_class_balance.py
│
├── experiments/                                   # Model artifacts, features (.npz), heads (.joblib), metrics & predictions
│   ├── proposed/
│   │   └── yolov8m_l1norm/                        # Primary YOLOv8m + Lasso + L1-OvR Logistic Regression run
│   ├── yolo_hybrids/
│   │   ├── yolov8l_detector_768/                  # YOLOv8l detector baseline (768 px)
│   │   ├── yolov8l_box_logreg/                    # YOLOv8l box-level LogReg hybrid
│   │   ├── yolov8l_l1_svm/                        # YOLOv8l + L1 selection + SVM hybrid
│   │   ├── yolov8l_pca_logreg/                    # YOLOv8l + PCA + LogReg hybrid
│   │   └── yolov8l_svm/                           # YOLOv8l + RBF-SVM hybrid
│   ├── cnn_baselines/
│   │   ├── efficientnet_b0/
│   │   ├── mobilenetv3_large/
│   │   ├── resnet50/
│   │   └── vgg16/
│   ├── detection_validation/
│   │   ├── run_val_primary/
│   │   └── run_val_secondary/
│   └── exploratory_yolo26/
│       └── class_audit.csv
│
├── results/
│   └── benchmark_comparison/                      # Unified 10-model evaluation tables, curves & plots
│       ├── classification_leaderboard.csv
│       ├── classification_per_class.csv
│       ├── classification_curves.csv
│       ├── detection_leaderboard.csv
│       ├── detection_per_class.csv
│       ├── detection_pr_at_50.csv
│       ├── evaluation_protocol.json
│       ├── model_inventory.csv
│       ├── test_manifest.csv
│       ├── training_history.csv
│       ├── plots/                                 # Leaderboard, ROC/PR & training-curve PNGs
│       └── per_model/                             # Per-model confusion matrices, metrics.json & predictions.csv
│
├── explainability/
│   └── gradcam_test_set/                          # Held-out test-set Layer 9 (SPPF) Grad-CAM outputs
│       ├── overview_grid_all_classes.png          # 3x3 overview grid across all 9 classes
│       ├── summary.csv                            # Exact probs, logits, raw_cam_max & spatial contrast flags
│       ├── alternaria_leaf_spot.png
│       ├── brown_spot.png
│       ├── frogeye_leaf_spot.png
│       ├── grey_spot.png
│       ├── healthy.png
│       ├── mosaic.png
│       ├── powdery_mildew.png
│       ├── rust.png
│       └── scab.png
│
└── figures/                                       # Publication-ready comparative & explainability figures
    ├── dataset_class_distribution.png
    ├── leaderboard_comparison.png
    ├── per_class_f1_heatmap.png
    ├── roc_and_pr_curves.png
    ├── l1_sparsity_layer_breakdown.png
    ├── confusion_matrix_error_analysis.png
    ├── efficiency_pareto_frontier.png
    ├── training_dynamics_comparison.png
    ├── cross_validation_stability.png
    ├── controlled_ablation_study.png
    ├── feature_correlation_importance.png
    ├── gradcam_multiscale_9classes.png
    ├── gradcam_boundary_error_diagnosis.png
    ├── gradcam_deletion_faithfulness.png
    └── gradcam_faithfulness_metrics.json
```

---

## Classification Leaderboard (Held-Out Test Set, `n = 400`)

Source: [`results/benchmark_comparison/classification_leaderboard.csv`](results/benchmark_comparison/classification_leaderboard.csv)

| Rank | Clean Model Name | Type | Input (px) | Params (M) | Accuracy | Macro-F1 | MCC | ROC-AUC | PR-AP | Coverage | Mean ms | p95 ms |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`yolov8m_l1norm`** *(Proposed)* | `image_hybrid` | 640 | 25.86 | **97.75%** | **0.9737** | **0.9746** | **0.9989** | **0.9902** | 100.0% | 19.14 | **24.93** |
| 2 | `yolov8l_l1_svm` | `image_hybrid` | 768 | 43.64 | 96.75% | 0.9629 | 0.9634 | 0.9976 | 0.9838 | 100.0% | 34.85 | 38.30 |
| 3 | `yolov8l_detector_768` | `detector` | 768 | 43.64 | 96.50% | 0.9730 | 0.9610 | 0.9854 | 0.9654 | 98.0% | 29.16 | 32.21 |
| 4 | `yolov8l_svm` | `image_hybrid` | 768 | 43.64 | 96.50% | 0.9599 | 0.9605 | 0.9962 | 0.9808 | 100.0% | 42.10 | 45.43 |
| 5 | `yolov8l_pca_logreg` | `image_hybrid` | 768 | 43.64 | 96.25% | 0.9575 | 0.9577 | 0.9981 | 0.9841 | 100.0% | 32.52 | 36.03 |
| 6 | `yolov8l_box_logreg` | `box_hybrid` | 768 | 43.64 | 95.75% | 0.9648 | 0.9525 | 0.9779 | 0.9527 | 98.0% | 25.63 | 32.64 |
| 7 | `mobilenetv3_large` | CNN | 224 | 4.21 | 95.75% | 0.9548 | 0.9520 | 0.9980 | 0.9860 | 100.0% | 17.34 | 43.27 |
| 8 | `efficientnet_b0` | CNN | 224 | 4.02 | 95.75% | 0.9539 | 0.9521 | 0.9974 | 0.9791 | 100.0% | 22.20 | 49.88 |
| 9 | `resnet50` | CNN | 224 | 23.53 | 95.25% | 0.9481 | 0.9466 | 0.9962 | 0.9757 | 100.0% | **13.95** | 31.95 |
| 10 | `vgg16` | CNN | 224 | 134.30 | 94.25% | 0.9405 | 0.9352 | 0.9962 | 0.9778 | 100.0% | 14.33 | 31.88 |

### Object-Detection Leaderboard (Evaluated Separately)

Source: [`results/benchmark_comparison/detection_leaderboard.csv`](results/benchmark_comparison/detection_leaderboard.csv)

| Clean Model Name | mAP@0.5 | mAP@0.5:0.95 | mAP@0.75 | mAR@100 |
| :--- | :---: | :---: | :---: | :---: |
| `yolov8l_detector_768` | **0.8825** | 0.6346 | **0.7400** | 0.7176 |
| `yolov8l_box_logreg` | 0.8695 | **0.6445** | 0.7396 | **0.7269** |

---

## Grad-CAM Explainability Summary

| Artifact | Split & Layer | Key Result |
| :--- | :--- | :--- |
| [`explainability/gradcam_test_set/overview_grid_all_classes.png`](explainability/gradcam_test_set/overview_grid_all_classes.png) | **Held-out Test**, `Layer 9 (SPPF)` | **9/9 correct** (`84.5%–98.0%`, mean **93.79%**), positive spatial contrast on all samples |
| [`figures/gradcam_multiscale_9classes.png`](figures/gradcam_multiscale_9classes.png) | Validation (cropped), `L5 / L9 / Fused` | 9/9 correct (`p = 0.908–0.988`); multi-scale localization across all 9 classes |
| [`figures/gradcam_boundary_error_diagnosis.png`](figures/gradcam_boundary_error_diagnosis.png) | Validation (cropped), Contrastive | `Runner-up − True` difference maps on 3 ambiguous boundary cases |
| [`figures/gradcam_deletion_faithfulness.png`](figures/gradcam_deletion_faithfulness.png) | Validation, Deletion (`0–80%`) | `L5` AUC **0.4028** (`−55.1% @20%`), `Fused` **0.4241** (`−49.5% @20%`) vs. Random **0.4882** (`−28.5% @20%`) |

---

## Naming Cross-Reference (Original Run IDs → Clean Names)

Original CSV files inside `results/benchmark_comparison/` retain their raw timestamped HPC run identifiers for strict auditability:

| Clean Folder Name | Original HPC Run ID |
| :--- | :--- |
| `yolov8m_l1norm` | `yolov8-l1norm-20261211-002330-396249` |
| `yolov8l_detector_768` | `yolov8l-d1-i768-4` |
| `yolov8l_box_logreg` | `yolov8l-logreg-20261211-044157-321342` |
| `yolov8l_l1_svm` | `yolov8l-l1-svm-20261211-045334-877199` |
| `yolov8l_pca_logreg` | `yolov8l-pca-logreg-20261211-050926-197059` |
| `yolov8l_svm` | `yolov8l-svm-20261211-052617-730425` |
| `efficientnet_b0` | `efficientnet-b0-20261213-191512-477349` |
| `mobilenetv3_large` | `mobilenetv3-large-20261213-192455-829972` |
| `resnet50` | `resnet50-20261213-184845-099826` |
| `vgg16` | `vgg16-20261213-190823-707259` |

---

## Target Classes & Dataset

**Nine classes:** `Alternaria leaf spot` · `Brown spot` · `Frogeye leaf spot` · `Grey spot` · `Healthy` · `Mosaic` · `Powdery mildew` · `Rust` · `Scab`

**Source (Roboflow):** `hybrid-8qcv7/apple-leaf-5rlik-1zwvv` (v1, CC BY 4.0; `N = 4,006` images split `2,804 / 802 / 400`).

*(Note: Individual prediction image filenames inside `predictions_val/` and `predictions_test/` intentionally retain their Roboflow stems so they stay joinable with `predictions_val.csv`, `predictions_test.csv`, and `test_manifest.csv`.)*

---

## Usage

**Core dependencies:** `torch`, `ultralytics`, `scikit-learn`, `numpy`, `matplotlib`, `opencv-python`, `joblib`, `scipy`, `pillow`.

```bash
# Run multi-scale Grad-CAM & deletion faithfulness (requires local YOLOv8m best.pt weights)
python src/explainability/generate_gradcam.py --image-dir <path/to/unannotated/images>

# Train YOLOv8 detector (configure APPLE_PROJECT / APPLE_WEIGHTS env vars)
python src/training/train_yolov8_detector.py
```

### Excluded Large & Non-Code Files

Per repository hygiene and GitHub size limits (`100 MB` blob cap), model checkpoints (`*.pt`, ~1.67 GB including two 512 MB VGG-16 files), the oversized raw dataset archive (`experiments/exploratory_yolo26/AppleDiseases Symptom Regions.v1i.yolo26.zip`, 617.76 MB), the redundant `comparison-*.zip` archive, Word documents (`*.docx`), extra markdown notes (`*.md` except this `README.md`), YAML/YML configs, notebooks (`*.ipynb`), `.ipynb_checkpoints/`, and `.venv/` are excluded via `.gitignore`.
