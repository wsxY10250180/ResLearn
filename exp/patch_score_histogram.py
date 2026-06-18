import argparse
import os

import numpy as np


DEFAULT_RECORD_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_score_records")


def _safe_name(value):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-=")
    return "".join(ch if ch in allowed else "_" for ch in str(value))


def _record_dir(plots_dir, seed, root_dir=None):
    root_dir = root_dir or DEFAULT_RECORD_ROOT
    abs_plots_dir = os.path.normpath(os.path.abspath(plots_dir))
    parts = abs_plots_dir.split(os.sep)
    if "results" in parts:
        parts = parts[parts.index("results") + 1:]
    else:
        parts = [os.path.basename(abs_plots_dir)]
    parts = [_safe_name(part) for part in parts if part]
    return os.path.join(root_dir, *parts, f"seed={seed}")


def get_patch_score_record_path(plots_dir, seed, object_name, root_dir=None):
    output_dir = _record_dir(plots_dir, seed, root_dir=root_dir)
    return os.path.join(output_dir, f"{_safe_name(object_name)}.npz")


def patch_score_records_exist(plots_dir, seed, object_names, root_dir=None):
    return all(
        os.path.exists(get_patch_score_record_path(plots_dir, seed, object_name, root_dir=root_dir))
        for object_name in object_names
    )


def add_patch_score_record(records, object_name, anomaly_type, sample_name, sample_path, scores, mask, image_label):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    mask = np.asarray(mask, dtype=np.uint8).reshape(-1)
    if scores.shape[0] != mask.shape[0]:
        raise ValueError(f"scores and mask must have the same length, got {scores.shape[0]} and {mask.shape[0]}")

    records.append({
        "object_name": object_name,
        "anomaly_type": anomaly_type,
        "sample_name": sample_name,
        "sample_path": sample_path,
        "image_label": int(image_label),
        "scores": scores,
        "mask": mask,
    })


def save_patch_score_records(records, plots_dir, seed, object_name, root_dir=None):
    if not records:
        return None

    output_path = get_patch_score_record_path(plots_dir, seed, object_name, root_dir=root_dir)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    np.savez_compressed(
        output_path,
        scores=np.stack([record["scores"] for record in records]),
        masks=np.stack([record["mask"] for record in records]),
        image_labels=np.asarray([record["image_label"] for record in records], dtype=np.uint8),
        object_names=np.asarray([record["object_name"] for record in records]),
        anomaly_types=np.asarray([record["anomaly_type"] for record in records]),
        sample_names=np.asarray([record["sample_name"] for record in records]),
        sample_paths=np.asarray([record["sample_path"] for record in records]),
    )
    return output_path


def _iter_record_files(input_path):
    if os.path.isfile(input_path):
        if input_path.endswith(".npz"):
            yield input_path
        return

    for dirpath, _, filenames in os.walk(input_path):
        for filename in filenames:
            if filename.endswith(".npz"):
                yield os.path.join(dirpath, filename)


def load_patch_scores(input_path):
    normal_scores = []
    abnormal_scores = []
    record_files = sorted(_iter_record_files(input_path))
    if not record_files:
        raise FileNotFoundError(f"No .npz patch score records found under {input_path}")

    for record_file in record_files:
        with np.load(record_file) as data:
            scores = np.asarray(data["scores"], dtype=np.float32).reshape(-1)
            masks = np.asarray(data["masks"]).reshape(-1) > 0
            if scores.shape[0] != masks.shape[0]:
                raise ValueError(f"scores and masks have different lengths in {record_file}")
            normal_scores.append(scores[~masks])
            abnormal_scores.append(scores[masks])

    normal_scores = np.concatenate(normal_scores) if normal_scores else np.asarray([], dtype=np.float32)
    abnormal_scores = np.concatenate(abnormal_scores) if abnormal_scores else np.asarray([], dtype=np.float32)
    return normal_scores, abnormal_scores


def load_patch_scores_by_category(input_path):
    category_scores = {}
    record_files = sorted(_iter_record_files(input_path))
    if not record_files:
        raise FileNotFoundError(f"No .npz patch score records found under {input_path}")

    for record_file in record_files:
        with np.load(record_file) as data:
            scores = np.asarray(data["scores"], dtype=np.float32)
            masks = np.asarray(data["masks"]) > 0
            object_names = data["object_names"] if "object_names" in data else None

            if scores.shape != masks.shape:
                raise ValueError(f"scores and masks have different shapes in {record_file}")
            if object_names is not None and len(object_names) != scores.shape[0]:
                raise ValueError(f"object_names length does not match scores in {record_file}")

            for idx in range(scores.shape[0]):
                category = str(object_names[idx]) if object_names is not None else os.path.splitext(os.path.basename(record_file))[0]
                normal_scores, abnormal_scores = category_scores.setdefault(category, ([], []))
                sample_scores = scores[idx].reshape(-1)
                sample_mask = masks[idx].reshape(-1)
                normal_scores.append(sample_scores[~sample_mask])
                abnormal_scores.append(sample_scores[sample_mask])

    result = {}
    for category, (normal_parts, abnormal_parts) in category_scores.items():
        normal_scores = np.concatenate(normal_parts) if normal_parts else np.asarray([], dtype=np.float32)
        abnormal_scores = np.concatenate(abnormal_parts) if abnormal_parts else np.asarray([], dtype=np.float32)
        result[category] = normal_scores, abnormal_scores
    return result


def _plot_patch_score_histogram(normal_scores, abnormal_scores, output_path, bins=80, density=True):
    if bins <= 0:
        raise ValueError("bins must be a positive integer")

    normal_scores = normal_scores[np.isfinite(normal_scores)]
    abnormal_scores = abnormal_scores[np.isfinite(abnormal_scores)]
    score_groups = [arr for arr in (normal_scores, abnormal_scores) if arr.size > 0]
    all_scores = np.concatenate(score_groups) if score_groups else np.asarray([], dtype=np.float32)
    if all_scores.size == 0:
        raise ValueError("No finite patch scores found to plot")

    if not output_path.lower().endswith(".pdf"):
        output_path += ".pdf"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    x_min, x_max = float(np.min(all_scores)), float(np.max(all_scores))
    if x_max <= x_min:
        pad = max(abs(x_min) * 0.05, 1e-3)
        x_min -= pad
        x_max += pad
    bin_edges = np.linspace(x_min, x_max, bins + 1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    if normal_scores.size > 0:
        ax.hist(
            normal_scores,
            bins=bin_edges,
            density=density,
            alpha=0.68,
            color="#2563EB",
            edgecolor="white",
            linewidth=0.35,
            label=f"Normal Patches (n={normal_scores.size:,})",
        )
    if abnormal_scores.size > 0:
        ax.hist(
            abnormal_scores,
            bins=bin_edges,
            density=density,
            alpha=0.62,
            color="#EF4444",
            edgecolor="white",
            linewidth=0.35,
            label=f"Abnormal Patches (n={abnormal_scores.size:,})",
        )

    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density" if density else "Frequency")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 35)
    ax.grid(axis="y", color="#CBD5E1", linewidth=0.8, alpha=0.55)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_patch_score_histogram(input_path=DEFAULT_RECORD_ROOT, output_path=None, bins=80, density=True):
    normal_scores, abnormal_scores = load_patch_scores(input_path)
    if output_path is None:
        output_dir = input_path if os.path.isdir(input_path) else os.path.dirname(input_path)
        output_path = os.path.join(output_dir, "patch_score_histogram.pdf")
    return _plot_patch_score_histogram(normal_scores, abnormal_scores, output_path, bins=bins, density=density)


def plot_patch_score_histograms_by_category(input_path=DEFAULT_RECORD_ROOT, output_dir=None, categories=None, bins=80, density=True):
    category_scores = load_patch_scores_by_category(input_path)
    selected_categories = set(categories) if categories else None

    if output_dir is None:
        output_dir = input_path if os.path.isdir(input_path) else os.path.dirname(input_path)
        output_dir = os.path.join(output_dir, "category_histograms")

    output_paths = []
    for category in sorted(category_scores):
        if selected_categories is not None and category not in selected_categories:
            continue
        normal_scores, abnormal_scores = category_scores[category]
        output_path = os.path.join(output_dir, f"{_safe_name(category)}_patch_score_histogram.pdf")
        saved_path = _plot_patch_score_histogram(normal_scores, abnormal_scores, output_path, bins=bins, density=density)
        output_paths.append(saved_path)

    if selected_categories is not None and not output_paths:
        raise ValueError(f"No matching categories found: {', '.join(sorted(selected_categories))}")
    return output_paths


def main():
    parser = argparse.ArgumentParser(description="Plot normal/abnormal patch anomaly score histograms.")
    parser.add_argument("--input", default=DEFAULT_RECORD_ROOT, help="A .npz record file or a directory containing record files.")
    parser.add_argument("--output", default=None, help="Output PDF path. Defaults to patch_score_histogram.pdf under input directory.")
    parser.add_argument("--by-category", action="store_true", help="Plot one PDF per object category.")
    parser.add_argument("--output-dir", default=None, help="Directory for category PDF files. Defaults to category_histograms under input directory.")
    parser.add_argument("--categories", nargs="+", default=None, help="Only plot these object categories, for example: bottle cable capsule.")
    parser.add_argument("--bins", type=int, default=80, help="Number of histogram bins.")
    parser.add_argument("--density", dest="density", action="store_true", default=True, help="Plot density on y-axis.")
    parser.add_argument("--frequency", dest="density", action="store_false", help="Plot raw frequency on y-axis.")
    args = parser.parse_args()

    if args.by_category or args.categories is not None:
        output_paths = plot_patch_score_histograms_by_category(
            input_path=args.input,
            output_dir=args.output_dir,
            categories=args.categories,
            bins=args.bins,
            density=args.density,
        )
        for output_path in output_paths:
            print(f"Saved histogram to {output_path}")
    else:
        output_path = plot_patch_score_histogram(
            input_path=args.input,
            output_path=args.output,
            bins=args.bins,
            density=args.density,
        )
        print(f"Saved histogram to {output_path}")


if __name__ == "__main__":
    main()
