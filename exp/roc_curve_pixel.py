import argparse
import os

import numpy as np
import tifffile as tiff
from PIL import Image
from sklearn.metrics import roc_curve, auc


def _parse_dataset_files(object_name, dataset_base_dir, anomaly_maps_dir):
    gt_filenames = []
    prediction_filenames = []

    test_dir = os.path.join(dataset_base_dir, object_name, "test")
    gt_base_dir = os.path.join(dataset_base_dir, object_name, "ground_truth")
    anomaly_maps_base_dir = os.path.join(anomaly_maps_dir, object_name, "test")

    anomaly_types = [
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d)) and d.replace("_", "").isalpha()
    ]

    for subdir in sorted(anomaly_types):
        test_dir_sub = os.path.join(test_dir, subdir)
        test_images = sorted([
            os.path.splitext(f)[0]
            for f in os.listdir(test_dir_sub)
        ])

        if subdir != "good" and subdir != "ok":
            gt_dir = os.path.join(gt_base_dir, subdir)
            all_files = os.listdir(gt_dir)
            suffix = all_files[0][len(test_images[0]):]
            gt_filenames.extend([
                os.path.join(gt_base_dir, subdir, f + suffix) for f in test_images
            ])
        else:
            gt_filenames.extend([None] * len(test_images))

        prediction_filenames.extend([
            os.path.join(anomaly_maps_base_dir, subdir, f) for f in test_images
        ])

    return gt_filenames, prediction_filenames


def _load_pixel_data(anomaly_maps_dir, dataset_root):
    all_objects_data = {}

    candidates = sorted([
        d for d in os.listdir(anomaly_maps_dir)
        if os.path.isdir(os.path.join(anomaly_maps_dir, d))
    ])
    objects = []
    for obj in candidates:
        test_dir = os.path.join(dataset_root, obj, "test")
        if os.path.isdir(test_dir):
            objects.append(obj)
    if not objects:
        raise FileNotFoundError(
            f"No valid objects found under {anomaly_maps_dir} "
            f"(none of the subdirectories have a matching test/ dir in {dataset_root})"
        )
    omitted = set(candidates) - set(objects)
    if omitted:
        print(f"  Skipping non-object directories: {sorted(omitted)}")

    for obj in objects:
        gt_files, pred_files = _parse_dataset_files(
            obj, dataset_root, anomaly_maps_dir
        )
        scores = []
        masks = []
        for gt_f, pred_base in zip(gt_files, pred_files):
            tiff_path = pred_base + ".tiff"
            if not os.path.exists(tiff_path):
                tiff_path = pred_base + ".tif"
            if not os.path.exists(tiff_path):
                raise FileNotFoundError(f"Missing .tiff file: {pred_base}")

            pred_map = tiff.imread(tiff_path).astype(np.float32)

            if gt_f is not None:
                gt_mask = np.asarray(Image.open(gt_f).convert("L")).astype(np.uint8)
            else:
                gt_mask = np.zeros(pred_map.shape, dtype=np.uint8)

            scores.append(pred_map.reshape(-1))
            masks.append((gt_mask > 0).reshape(-1))

        all_objects_data[obj] = {
            "scores": np.concatenate(scores),
            "masks": np.concatenate(masks),
        }

    if not all_objects_data:
        raise FileNotFoundError(
            f"No objects found under {anomaly_maps_dir}"
        )
    return all_objects_data


def _mean_roc_curve(objects_data):
    mean_fpr = np.linspace(0, 1, 200)
    tprs, aurocs = [], []
    for obj_data in objects_data.values():
        fpr, tpr, _ = roc_curve(obj_data["masks"], obj_data["scores"])
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        aurocs.append(auc(fpr, tpr))
    return mean_fpr, np.mean(tprs, axis=0), np.mean(aurocs)


def plot_roc_curve_pixel(input_a, input_b, label_a="Method A", label_b="Method B",
                         output_path=None, dataset_root=None):
    objects_a = _load_pixel_data(input_a, dataset_root)
    objects_b = _load_pixel_data(input_b, dataset_root)

    fpr_a, tpr_a, mean_auroc_a = _mean_roc_curve(objects_a)
    fpr_b, tpr_b, mean_auroc_b = _mean_roc_curve(objects_b)

    if output_path is None:
        output_dir = input_a if os.path.isdir(input_a) else os.path.dirname(input_a)
        output_path = os.path.join(output_dir, "roc_curve_pixel.pdf")
    if not output_path.lower().endswith(".pdf"):
        output_path += ".pdf"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)

    for obj_data in objects_a.values():
        fpr, tpr, _ = roc_curve(obj_data["masks"], obj_data["scores"])
        ax.plot(fpr, tpr, color="#2563EB", linewidth=0.5, alpha=0.25)
    ax.plot(fpr_a, tpr_a, color="#2563EB", linewidth=1.8,
            label=f"{label_a} (AUROC={mean_auroc_a:.4f})")

    for obj_data in objects_b.values():
        fpr, tpr, _ = roc_curve(obj_data["masks"], obj_data["scores"])
        ax.plot(fpr, tpr, color="#EF4444", linewidth=0.5, alpha=0.25)
    ax.plot(fpr_b, tpr_b, color="#EF4444", linewidth=1.8,
            label=f"{label_b} (AUROC={mean_auroc_b:.4f})")

    ax.plot([0, 1], [0, 1], color="#94A3B8", linewidth=0.9, linestyle="--", alpha=0.6, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(color="#CBD5E1", linewidth=0.8, alpha=0.42)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, loc="lower right")
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot pixel-level ROC curve comparison (uses .tiff anomaly maps + original GT masks)."
    )
    parser.add_argument("--input-a", required=True,
                        help="Path to method A anomaly_maps/seed=N directory.")
    parser.add_argument("--input-b", required=True,
                        help="Path to method B anomaly_maps/seed=N directory.")
    parser.add_argument("--label-a", default="Method A", help="Legend label for method A.")
    parser.add_argument("--label-b", default="Method B", help="Legend label for method B.")
    parser.add_argument("--dataset-root", required=True,
                        help="Root directory of the dataset (e.g. /path/to/MVTec).")
    parser.add_argument("--output", default=None,
                        help="Output PDF path. Defaults to roc_curve_pixel.pdf under input-a directory.")
    args = parser.parse_args()

    print(f"[roc_curve_pixel] Using .tiff from anomaly maps + GT masks from {args.dataset_root}")
    output_path = plot_roc_curve_pixel(
        input_a=args.input_a,
        input_b=args.input_b,
        label_a=args.label_a,
        label_b=args.label_b,
        output_path=args.output,
        dataset_root=args.dataset_root,
    )
    print(f"Saved pixel-level ROC curve to {output_path}")


if __name__ == "__main__":
    main()
