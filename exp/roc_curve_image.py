import argparse
import os

import numpy as np
from sklearn.metrics import roc_curve, auc


def _iter_record_files(input_path):
    if os.path.isfile(input_path):
        if input_path.endswith(".npz"):
            yield input_path
        return
    for dirpath, _, filenames in os.walk(input_path):
        for filename in filenames:
            if filename.endswith(".npz"):
                yield os.path.join(dirpath, filename)


def _group_image_level_data(record_files):
    objs = {}
    for record_file in record_files:
        with np.load(record_file) as data:
            scores = np.asarray(data["scores"], dtype=np.float32)
            image_labels = np.asarray(data["image_labels"], dtype=np.uint8)
            object_names = data["object_names"]
            for i in range(len(object_names)):
                obj = str(object_names[i])
                patch_scores = scores[i].reshape(-1)
                k = max(1, int(len(patch_scores) * 0.01))
                img_score = float(np.mean(np.sort(patch_scores)[-k:]))
                objs.setdefault(obj, {"scores": [], "labels": []})
                objs[obj]["scores"].append(img_score)
                objs[obj]["labels"].append(int(image_labels[i]))
    return objs


def _load_data(input_path):
    record_files = sorted(_iter_record_files(input_path))
    if not record_files:
        raise FileNotFoundError(f"No .npz patch score records found under {input_path}")
    return _group_image_level_data(record_files)


def _mean_roc_curve(objects_data):
    mean_fpr = np.linspace(0, 1, 200)
    tprs, aurocs = [], []
    for obj_data in objects_data.values():
        fpr, tpr, _ = roc_curve(obj_data["labels"], obj_data["scores"])
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        aurocs.append(auc(fpr, tpr))
    return mean_fpr, np.mean(tprs, axis=0), np.mean(aurocs)


def plot_roc_curve_image(input_a, input_b, label_a="Method A", label_b="Method B", output_path=None):
    objects_a = _load_data(input_a)
    objects_b = _load_data(input_b)

    fpr_a, tpr_a, mean_auroc_a = _mean_roc_curve(objects_a)
    fpr_b, tpr_b, mean_auroc_b = _mean_roc_curve(objects_b)

    if output_path is None:
        output_dir = input_a if os.path.isdir(input_a) else os.path.dirname(input_a)
        output_path = os.path.join(output_dir, "roc_curve_image.pdf")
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
        fpr, tpr, _ = roc_curve(obj_data["labels"], obj_data["scores"])
        ax.plot(fpr, tpr, color="#2563EB", linewidth=0.5, alpha=0.25)
    ax.plot(fpr_a, tpr_a, color="#2563EB", linewidth=1.8,
            label=f"{label_a} (AUROC={mean_auroc_a:.4f})")

    for obj_data in objects_b.values():
        fpr, tpr, _ = roc_curve(obj_data["labels"], obj_data["scores"])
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
    parser = argparse.ArgumentParser(description="Plot image-level ROC curve comparison.")
    parser.add_argument("--input-a", required=True, help="Path to method A patch score records (directory or .npz file).")
    parser.add_argument("--input-b", required=True, help="Path to method B patch score records (directory or .npz file).")
    parser.add_argument("--label-a", default="Method A", help="Legend label for method A.")
    parser.add_argument("--label-b", default="Method B", help="Legend label for method B.")
    parser.add_argument("--output", default=None, help="Output PDF path. Defaults to roc_curve_image.pdf under input-a directory.")
    args = parser.parse_args()

    output_path = plot_roc_curve_image(
        input_a=args.input_a,
        input_b=args.input_b,
        label_a=args.label_a,
        label_b=args.label_b,
        output_path=args.output,
    )
    print(f"Saved image-level ROC curve to {output_path}")


if __name__ == "__main__":
    main()
