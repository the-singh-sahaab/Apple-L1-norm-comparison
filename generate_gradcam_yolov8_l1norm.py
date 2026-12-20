"""Reproducible Exact Grad-CAM Suite for YOLOv8-L1norm (Apple Leaf Disease).

Computes exact PyTorch autograd Grad-CAM maps by differentiating the sparse
L1-OvR Logistic Regression class logit s_k(x) directly back through the frozen
YOLOv8m multi-scale backbone layers [1, 3, 5, 7, 9] (GAP + GMP pooling).

Outputs saved to draft_figures/:
  - fig12_gradcam_9classes_grid.png
  - fig13_gradcam_error_diagnosis.png
  - fig14_gradcam_faithfulness_and_layer_energy.png
  - gradcam_faithfulness_metrics.json

Usage (default uses clean banner-cropped val images in workspace):
  python generate_gradcam_yolov8_l1norm.py
"""
import argparse
import json
import warnings
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
CLASSES = [
    "Alternaria leaf spot", "Brown spot", "Frogeye leaf spot", "Grey spot",
    "Healthy", "Mosaic", "Powdery mildew", "Rust", "Scab"
]
LAYERS = [1, 3, 5, 7, 9]
TARGET_CAM_LAYERS = [5, 7, 9]


def crop_top_banner(bgr_img: np.ndarray, default_check: int = 60) -> np.ndarray:
    """Crop solid dark prediction header strip if present above a clean leaf frame."""
    dark_frac = (bgr_img.max(axis=2) < 40).mean(axis=1)
    banner_h = 0
    for r in range(min(default_check, bgr_img.shape[0])):
        if dark_frac[r] > 0.70:
            banner_h = r + 1
        else:
            break
    # Guard against naturally dark top rows (only crop typical 20-40px UI banners)
    if 15 <= banner_h <= 45:
        return bgr_img[banner_h:]
    return bgr_img


class Yolov8L1GradCAM:
    def __init__(self, detector_pt: Path, hybrid_joblib: Path):
        self.det = YOLO(str(detector_pt))
        self.net = self.det.model.float().eval()
        for p in self.net.parameters():
            p.requires_grad_(True)
        self.letterbox = LetterBox(new_shape=(640, 640), auto=True, stride=int(self.net.stride.max().item()))

        hm = joblib.load(hybrid_joblib)
        pipe = hm["pipeline"]
        scaler = pipe.named_steps["scaler"]
        self.sel_idx = np.flatnonzero(pipe.named_steps["selector"].get_support())
        clf = pipe.named_steps["classifier"]

        self.mean_t = torch.from_numpy(scaler.mean_[self.sel_idx]).float()
        self.scale_t = torch.from_numpy(scaler.scale_[self.sel_idx]).float()
        self.W_t = torch.from_numpy(clf.coef_).float()
        self.b_t = torch.from_numpy(clf.intercept_).float()

    def _preprocess(self, bgr_img: np.ndarray):
        resized = self.letterbox(image=bgr_img)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).float() / 255.0
        return rgb, tensor

    @torch.no_grad()
    def predict_proba(self, bgr_img: np.ndarray) -> np.ndarray:
        _, tensor = self._preprocess(bgr_img)
        feats = {}
        handles = [self.net.model[li].register_forward_hook(lambda _m, _i, o, idx=li: feats.__setitem__(idx, o)) for li in LAYERS]
        self.net(tensor)
        for h in handles:
            h.remove()
        vecs = []
        for li in LAYERS:
            fm = feats[li]
            vecs.append(fm.mean(dim=(2, 3)))
            vecs.append(fm.amax(dim=(2, 3)))
        x = torch.cat(vecs, dim=1)[0]
        x_sel = (x[self.sel_idx] - self.mean_t) / self.scale_t
        logits = self.W_t @ x_sel + self.b_t
        probs = torch.sigmoid(logits)
        probs = probs / probs.sum()
        return probs.numpy()

    def compute_cams(self, bgr_img: np.ndarray, target_class: int | None = None):
        rgb, tensor = self._preprocess(bgr_img)
        H_out, W_out = rgb.shape[:2]
        self.net.zero_grad(set_to_none=True)
        tensor.requires_grad_(True)

        feats = {}
        def make_hook(idx):
            def hook(_m, _i, o):
                feats[idx] = o
                o.retain_grad()
            return hook

        handles = [self.net.model[li].register_forward_hook(make_hook(li)) for li in LAYERS]
        self.net(tensor)
        for h in handles:
            h.remove()

        vecs = []
        for li in LAYERS:
            fm = feats[li]
            vecs.append(fm.mean(dim=(2, 3)))
            vecs.append(fm.amax(dim=(2, 3)))
        x = torch.cat(vecs, dim=1)[0]
        x_sel = (x[self.sel_idx] - self.mean_t) / self.scale_t
        logits = self.W_t @ x_sel + self.b_t
        probs = torch.sigmoid(logits)
        probs = probs / probs.sum()

        pred_k = int(probs.argmax().item())
        cls_k = pred_k if target_class is None else int(target_class)
        logits[cls_k].backward()

        cams = {}
        grad_norms = {}
        for li in TARGET_CAM_LAYERS:
            A = feats[li][0].detach()       # (C, h, w)
            G = feats[li].grad[0].detach()  # (C, h, w)
            grad_norms[li] = float(G.norm().item())
            weights = G.mean(dim=(1, 2), keepdim=True)  # classic Grad-CAM α_c
            cam = torch.relu((weights * A).sum(dim=0)).numpy()
            if cam.max() > 1e-8:
                cam = cam / cam.max()
            cam_up = cv2.resize(cam, (W_out, H_out), interpolation=cv2.INTER_CUBIC)
            cam_up = np.clip(cam_up, 0.0, 1.0)
            if cam_up.max() > 1e-8:
                cam_up = cam_up / cam_up.max()
            cams[li] = cam_up

        # Multi-scale fused Grad-CAM weighted by per-layer gradient energy
        w_sum = sum(grad_norms.values()) + 1e-12
        fused = sum((grad_norms[li] / w_sum) * cams[li] for li in TARGET_CAM_LAYERS)
        if fused.max() > 1e-8:
            fused = fused / fused.max()
        cams["fused"] = fused

        return {
            "rgb_letterbox": rgb,
            "probs": probs.detach().numpy(),
            "pred_class": pred_k,
            "target_class": cls_k,
            "cams": cams,
            "grad_norms": grad_norms,
        }


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.48, cmap: int = cv2.COLORMAP_JET) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cmap)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * heat.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def find_image_file(img_dir: Path, stem_name: str) -> Path:
    candidates = [img_dir / stem_name, img_dir / f"{stem_name}.jpg"]
    for c in candidates:
        if c.is_file():
            return c
    matches = list(img_dir.glob(f"{stem_name}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate {stem_name} in {img_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=ROOT / "efficientnet-b0-20261213-191512-477349/predictions_val")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "draft_figures")
    parser.add_argument("--crop-banner", action="store_true", default=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    l1_dir = ROOT / "yolov8-l1norm-20261211-002330-396249"
    engine = Yolov8L1GradCAM(l1_dir / "detector/weights/best.pt", l1_dir / "hybrid_model.joblib")

    # Select 1 high-confidence clean image per class using saved features_val.npz
    with np.load(l1_dir / "features_val.npz") as d:
        Xv, yv, imgsv = d["X"], d["y"], d["images"]
    hm = joblib.load(l1_dir / "hybrid_model.joblib")
    probs_saved = hm["pipeline"].predict_proba(Xv)
    preds_saved = probs_saved.argmax(axis=1)

    rep_paths = []
    for k in range(9):
        idxs = np.flatnonzero((yv == k) & (preds_saved == k))
        best_i = idxs[np.argmax(probs_saved[idxs, k])]
        fname = Path(str(imgsv[best_i])).name
        rep_paths.append((k, fname, find_image_file(args.image_dir, fname)))

    print("Computing exact Grad-CAM across 9 representative class images...")
    fig12, axes12 = plt.subplots(9, 4, figsize=(13.0, 25.5), gridspec_kw={"wspace": 0.05, "hspace": 0.24})
    col_titles = [
        "Clean Leaf Image\n(Banner Cropped)",
        "Layer 5 Conv Grad-CAM\n(38×40, Fine Lesion Scale)",
        "Layer 9 SPPF Grad-CAM\n(19×20, Sparse L1 Semantics)",
        "Multi-Scale Fused\nYOLOv8-L1norm Grad-CAM",
    ]
    for c, ct in enumerate(col_titles):
        axes12[0, c].set_title(ct, fontsize=11, fontweight="bold", pad=10)

    rep_results = []
    for r, (true_k, fname, fpath) in enumerate(rep_paths):
        bgr = cv2.imread(str(fpath))
        if args.crop_banner:
            bgr = crop_top_banner(bgr)
        res = engine.compute_cams(bgr, target_class=true_k)
        rep_results.append((true_k, fname, bgr, res))
        rgb = res["rgb_letterbox"]
        p_pred = res["probs"][res["pred_class"]]
        p_true = res["probs"][true_k]
        ok_mark = "✓" if res["pred_class"] == true_k else "✗"
        print(f"  Class {true_k} ({CLASSES[true_k]:20s}) | {fname[:28]:28s} | pred={res['pred_class']} (p={p_pred:.3f}) {ok_mark}")

        panels = [
            rgb,
            overlay_cam(rgb, res["cams"][5], alpha=0.46),
            overlay_cam(rgb, res["cams"][9], alpha=0.46),
            overlay_cam(rgb, res["cams"]["fused"], alpha=0.48),
        ]
        for c, img_p in enumerate(panels):
            ax = axes12[r, c]
            ax.imshow(img_p)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC"); sp.set_linewidth(0.7)
        axes12[r, 0].set_ylabel(
            f"{CLASSES[true_k]}\nPred: {CLASSES[res['pred_class']]}\n(p = {p_true:.3f}) {ok_mark}",
            fontsize=9.2, fontweight="bold",
            color="#005A00" if res["pred_class"] == true_k else "#A00000",
            labelpad=8,
        )

    fig12.suptitle(
        "Figure 12: Exact Autograd Grad-CAM Across All 9 Apple Leaf Disease Classes — YOLOv8-L1norm\n"
        "(Clean Banner-Cropped Validation Images; Gradients Backpropagated from Sparse L1-OvR Class Logit)",
        fontsize=13.2, fontweight="bold", y=0.922,
    )
    fig12.savefig(args.out_dir / "fig12_gradcam_9classes_grid.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig12)

    # -----------------------------------------------------------------
    # FIG 13: Contrastive Error-Diagnosis Grad-CAM (3 real val errors)
    # -----------------------------------------------------------------
    err_candidates = [
        ("Alternaria-leaf-spot-197-_jpg.rf.7b7cff8c17daa56600dc1319904e3737.jpg", 0),
        ("Grey-spot-264-_jpg.rf.9e2ed8723eb7c97d11c3e7dc0a0a3006.jpg", 3),
        ("Powdery-mildew-2307-_jpg.rf.0c791782c2ba76cfcdbe362c64d852ae.jpg", 6),
    ]
    print("\nComputing contrastive Grad-CAM on boundary / misclassified cases...")
    fig13, axes13 = plt.subplots(len(err_candidates), 4, figsize=(13.6, 9.6), gridspec_kw={"wspace": 0.08, "hspace": 0.28})
    c_titles13 = [
        "Clean Leaf Image",
        "Fused Grad-CAM\nfor TRUE Class",
        "Fused Grad-CAM\nfor RUNNER-UP Class",
        "Contrastive Diff (Runner-up − True)\nRed=Runner-up  |  Blue=True",
    ]
    for c, ct in enumerate(c_titles13):
        axes13[0, c].set_title(ct, fontsize=10.5, fontweight="bold", pad=10)

    for r, (fname, true_k) in enumerate(err_candidates):
        fpath = find_image_file(args.image_dir, fname)
        bgr = crop_top_banner(cv2.imread(str(fpath)))
        probs_live = engine.predict_proba(bgr)
        pred_k = int(probs_live.argmax())
        if pred_k == true_k:
            # Pick top runner-up class for contrastive comparison if live prediction differs slightly
            order = np.argsort(probs_live)[::-1]
            pred_k = int(order[1])
            mode_lbl = "Runner-up"
        else:
            mode_lbl = "Predicted"
        res_t = engine.compute_cams(bgr, target_class=true_k)
        res_p = engine.compute_cams(bgr, target_class=pred_k)
        rgb = res_t["rgb_letterbox"]
        cam_t = res_t["cams"]["fused"]
        cam_p = res_p["cams"]["fused"]
        diff = cam_p - cam_t  # [-1, +1]
        print(f"  {fname[:30]:30s} | True={CLASSES[true_k]} ({probs_live[true_k]:.3f}) | {mode_lbl}={CLASSES[pred_k]} ({probs_live[pred_k]:.3f})")

        axes13[r, 0].imshow(rgb)
        axes13[r, 1].imshow(overlay_cam(rgb, cam_t, alpha=0.48))
        axes13[r, 2].imshow(overlay_cam(rgb, cam_p, alpha=0.48))
        im_d = axes13[r, 3].imshow(diff, cmap="bwr", vmin=-0.85, vmax=0.85)
        for c in range(4):
            axes13[r, c].set_xticks([]); axes13[r, c].set_yticks([])
        axes13[r, 0].set_ylabel(
            f"True: {CLASSES[true_k]}\n(p={probs_live[true_k]:.3f})\n{mode_lbl}: {CLASSES[pred_k]}\n(p={probs_live[pred_k]:.3f})",
            fontsize=8.6, fontweight="bold", labelpad=8,
        )
        fig13.colorbar(im_d, ax=axes13[r, 3], fraction=0.046, pad=0.02)

    fig13.suptitle(
        "Figure 13: Contrastive Error-Diagnosis Grad-CAM on Visually Ambiguous Boundary Cases\n"
        "(Explaining Alternaria ↔ Grey Spot and Diffuse-Lesion Class Confusion in YOLOv8-L1norm)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig13.savefig(args.out_dir / "fig13_gradcam_error_diagnosis.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig13)

    # -----------------------------------------------------------------
    # FIG 14: Quantitative Deletion Faithfulness Validation (all 9 classes)
    # -----------------------------------------------------------------
    print("\nRunning quantitative Deletion Faithfulness test across 9 representative class images...")
    fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    methods = ["fused", 9, 7, 5, "random"]
    method_labels = {
        "fused": "Multi-Scale Fused L1-Grad-CAM",
        9: "Layer 9 SPPF Grad-CAM",
        7: "Layer 7 Conv Grad-CAM",
        5: "Layer 5 Conv Grad-CAM",
        "random": "Random Masking Baseline (5 trials)",
    }
    curves = {m: [] for m in methods}

    for true_k, fname, bgr, res in rep_results:
        H, W = bgr.shape[:2]
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mean_color = rgb_orig.mean(axis=(0, 1)).astype(np.uint8)
        base_prob = float(engine.predict_proba(bgr)[true_k])
        # Map letterboxed CAM back to original crop resolution by resizing letterbox region
        # (For 485x512 near-square images, center unpad matches LetterBox exactly)
        lb_h, lb_w = res["rgb_letterbox"].shape[:2]
        # Compute LetterBox scale & pad used by Ultralytics
        gain = min(lb_h / H, lb_w / W)
        new_unpad = (int(round(W * gain)), int(round(H * gain)))
        dw = (lb_w - new_unpad[0]) / 2.0
        dh = (lb_h - new_unpad[1]) / 2.0
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))

        for m in methods:
            if m == "random":
                rng_curves = []
                for seed in range(5):
                    rng = np.random.default_rng(100 * true_k + seed)
                    order = rng.permutation(H * W)
                    row_p = []
                    for f in fracs:
                        if f == 0.0:
                            row_p.append(1.0)
                            continue
                        n_mask = int(f * H * W)
                        masked = rgb_orig.copy().reshape(-1, 3)
                        masked[order[:n_mask]] = mean_color
                        masked_bgr = cv2.cvtColor(masked.reshape(H, W, 3), cv2.COLOR_RGB2BGR)
                        p = float(engine.predict_proba(masked_bgr)[true_k]) / max(base_prob, 1e-6)
                        row_p.append(min(1.5, p))
                    rng_curves.append(row_p)
                curves[m].append(np.mean(rng_curves, axis=0))
            else:
                cam_lb = res["cams"][m]
                cam_unpad = cam_lb[top:top + new_unpad[1], left:left + new_unpad[0]]
                cam_orig = cv2.resize(cam_unpad, (W, H), interpolation=cv2.INTER_LINEAR)
                order = np.argsort(cam_orig.reshape(-1))[::-1]
                row_p = []
                for f in fracs:
                    if f == 0.0:
                        row_p.append(1.0)
                        continue
                    n_mask = int(f * H * W)
                    masked = rgb_orig.copy().reshape(-1, 3)
                    masked[order[:n_mask]] = mean_color
                    masked_bgr = cv2.cvtColor(masked.reshape(H, W, 3), cv2.COLOR_RGB2BGR)
                    p = float(engine.predict_proba(masked_bgr)[true_k]) / max(base_prob, 1e-6)
                    row_p.append(min(1.5, p))
                curves[m].append(np.array(row_p))

    summary_metrics = {}
    colors_m = {"fused": "#D62728", 9: "#1F77B4", 7: "#2CA02C", 5: "#FF7F0E", "random": "#7F7F7F"}
    styles_m = {"fused": "-", 9: "--", 7: "-.", 5: ":", "random": "--"}

    fig14, axes14 = plt.subplots(1, 2, figsize=(14.6, 5.2), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.24})
    ax_c, ax_b = axes14
    frac_pct = np.array(fracs) * 100
    for m in methods:
        arr = np.vstack(curves[m])  # (9, 9)
        mean_c = arr.mean(axis=0)
        sem_c = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
        auc = float(np.trapezoid(mean_c, fracs) / 0.8)  # normalized [0,1]
        drop20 = float(1.0 - mean_c[2]) * 100.0
        drop40 = float(1.0 - mean_c[4]) * 100.0
        summary_metrics[str(m)] = {
            "label": method_labels[m],
            "normalized_deletion_auc": round(auc, 4),
            "prob_drop_at_20pct": round(drop20, 2),
            "prob_drop_at_40pct": round(drop40, 2),
            "mean_curve": [round(float(v), 4) for v in mean_c],
        }
        lw = 2.6 if m == "fused" else 1.8
        ax_c.plot(frac_pct, mean_c, color=colors_m[m], linestyle=styles_m[m], linewidth=lw, marker="o", markersize=4.5,
                  label=f"{method_labels[m]} (AUC={auc:.3f})")
        ax_c.fill_between(frac_pct, mean_c - sem_c, mean_c + sem_c, color=colors_m[m], alpha=0.10)
        print(f"  {method_labels[m]:34s}: Norm Del AUC={auc:.4f}, Drop@20%={drop20:.1f}%, Drop@40%={drop40:.1f}%")

    ax_c.set_xlabel("Top-Salient Pixels Masked (% of Image, Mean-RGB Fill)")
    ax_c.set_ylabel("Retained Relative Target-Class Probability (p / p₀)")
    ax_c.set_ylim(0.0, 1.12)
    ax_c.grid(alpha=0.25, linestyle="--")
    ax_c.legend(loc="lower left", fontsize=7.9, frameon=True)
    ax_c.set_title("(A) Grad-CAM Deletion Faithfulness Curves (Lower AUC = Better)")

    # Panel B: Bar chart of Deletion AUC & Drop@20%
    m_keys = [str(m) for m in methods]
    aucs = [summary_metrics[k]["normalized_deletion_auc"] for k in m_keys]
    drops = [summary_metrics[k]["prob_drop_at_20pct"] for k in m_keys]
    ym = np.arange(len(m_keys))
    bars = ax_b.barh(ym, aucs, color=[colors_m[m] for m in methods], edgecolor="black", linewidth=0.5, height=0.56)
    for i, (a, d20) in enumerate(zip(aucs, drops)):
        ax_b.text(a + 0.015, i, f"AUC={a:.3f}  (−{d20:.1f}% @20%)", va="center", fontsize=8.0,
                  fontweight="bold" if i == 0 else "normal")
    ax_b.set_yticks(ym)
    ax_b.set_yticklabels([method_labels[m].replace(" Baseline (5 trials)", "") for m in methods], fontsize=8.5)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 1.25)
    ax_b.set_xlabel("Normalized Deletion AUC (0–80% masked; lower = more faithful)")
    ax_b.grid(axis="x", alpha=0.25, linestyle="--")
    ax_b.set_title("(B) Quantitative Faithfulness Summary (n = 9 Classes)")

    fig14.suptitle("Figure 14: Quantitative Deletion Faithfulness Validation of YOLOv8-L1norm Grad-CAM Maps", fontsize=13.2, fontweight="bold", y=1.02)
    fig14.savefig(args.out_dir / "fig14_gradcam_faithfulness_and_layer_energy.png", dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig14)

    (args.out_dir / "gradcam_faithfulness_metrics.json").write_text(json.dumps(summary_metrics, indent=2), encoding="utf-8")
    print("\nSaved fig12, fig13, fig14 and gradcam_faithfulness_metrics.json to:", args.out_dir)


if __name__ == "__main__":
    main()
