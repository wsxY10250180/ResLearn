import argparse
import os

import numpy as np


DEFAULT_RECORD_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "residual_feature_records")


def _safe_name(value):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-=")
    return "".join(ch if ch in allowed else "_" for ch in str(value))


def _record_dir(plots_dir, seed, object_name, anomaly_type, root_dir=None):
    root_dir = root_dir or DEFAULT_RECORD_ROOT
    abs_plots_dir = os.path.normpath(os.path.abspath(plots_dir))
    parts = abs_plots_dir.split(os.sep)
    if "results" in parts:
        parts = parts[parts.index("results") + 1:]
    else:
        parts = [os.path.basename(abs_plots_dir)]
    parts = [_safe_name(part) for part in parts if part]
    return os.path.join(root_dir, *parts, f"seed={seed}", _safe_name(object_name), _safe_name(anomaly_type))


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _to_2d_features(value, name):
    value = _to_numpy(value).astype(np.float32)
    value = np.squeeze(value)
    if value.ndim == 1:
        value = value.reshape(1, -1)
    elif value.ndim > 2:
        value = value.reshape(-1, value.shape[-1])
    if value.ndim != 2:
        raise ValueError(f"{name} must be 2D after squeeze, got shape {value.shape}")
    return value


def _to_1d_mask(value):
    value = _to_numpy(value)
    return (np.squeeze(value).reshape(-1) > 0).astype(np.uint8)


def save_residual_feature_record(
        plots_dir,
        seed,
        object_name,
        anomaly_type,
        sample_name,
        sample_path,
        residual_features,
        mask,
        *_,
        root_dir=None):
    residual_features = _to_2d_features(residual_features, "residual_features")
    mask = _to_1d_mask(mask)
    if residual_features.shape[0] != mask.shape[0]:
        raise ValueError(f"residual feature count and mask length differ: {residual_features.shape[0]} vs {mask.shape[0]}")

    output_dir = _record_dir(plots_dir, seed, object_name, anomaly_type, root_dir=root_dir)
    os.makedirs(output_dir, exist_ok=True)
    sample_stem = os.path.splitext(os.path.basename(sample_name))[0]
    output_path = os.path.join(output_dir, f"{_safe_name(sample_stem)}.npz")

    np.savez_compressed(
        output_path,
        residual_features=residual_features,
        masks=mask,
        object_name=np.asarray(object_name),
        anomaly_type=np.asarray(anomaly_type),
        sample_name=np.asarray(sample_name),
        sample_path=np.asarray(sample_path),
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


def _sample_rows(values, max_rows, rng):
    if max_rows is None or values.shape[0] <= max_rows:
        return values
    indices = rng.choice(values.shape[0], size=max_rows, replace=False)
    return values[np.sort(indices)]


def load_residual_feature_groups(input_path, object_name=None, anomaly_type=None, max_normal=5000, max_abnormal=5000, random_seed=0):
    normal_features = []
    abnormal_features = []
    available_objects = set()
    available_anomaly_types = set()
    record_files = sorted(_iter_record_files(input_path))
    if not record_files:
        raise FileNotFoundError(f"No .npz residual feature records found under {input_path}")

    for record_file in record_files:
        with np.load(record_file) as data:
            record_object = str(data["object_name"]) if "object_name" in data else None
            record_anomaly_type = str(data["anomaly_type"]) if "anomaly_type" in data else None
            if record_object is not None:
                available_objects.add(record_object)
            if record_anomaly_type is not None:
                available_anomaly_types.add(record_anomaly_type)
            if object_name is not None and record_object != object_name:
                continue
            if anomaly_type is not None and record_anomaly_type != anomaly_type:
                continue

            residual_features = np.asarray(data["residual_features"], dtype=np.float32)
            masks = np.asarray(data["masks"]).reshape(-1) > 0
            if residual_features.shape[0] != masks.shape[0]:
                raise ValueError(f"residual feature count and mask length differ in {record_file}")
            normal_features.append(residual_features[~masks])
            abnormal_features.append(residual_features[masks])

    if not normal_features and not abnormal_features:
        raise ValueError(
            "No residual feature records matched the requested filters. "
            f"Requested object={object_name}, anomaly_type={anomaly_type}. "
            f"Available objects={sorted(available_objects)}, "
            f"available anomaly types={sorted(available_anomaly_types)}"
        )

    normal_features = np.concatenate(normal_features, axis=0) if normal_features else np.empty((0, 0), dtype=np.float32)
    abnormal_features = np.concatenate(abnormal_features, axis=0) if abnormal_features else np.empty((0, normal_features.shape[-1]), dtype=np.float32)

    rng = np.random.default_rng(random_seed)
    normal_features = _sample_rows(normal_features, max_normal, rng)
    abnormal_features = _sample_rows(abnormal_features, max_abnormal, rng)
    return normal_features, abnormal_features


def _pca_2d(groups):
    groups = [group.astype(np.float32) for group in groups]
    non_empty = [group for group in groups if group.size > 0]
    if not non_empty:
        raise ValueError("No features found to project")
    all_features = np.concatenate(non_empty, axis=0).astype(np.float32)
    all_features = all_features[np.all(np.isfinite(all_features), axis=1)]
    if all_features.shape[0] == 0:
        raise ValueError("No finite features found to project")

    mean = all_features.mean(axis=0, keepdims=True)
    centered = all_features - mean
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    components = components[:2]
    if components.shape[0] == 1:
        components = np.vstack([components, np.zeros_like(components)])

    projected_groups = []
    for group in groups:
        if group.size == 0:
            projected_groups.append(np.empty((0, 2), dtype=np.float32))
        else:
            projected_groups.append((group.astype(np.float32) - mean) @ components.T)
    return projected_groups


def plot_residual_feature_scatter(
        input_path=DEFAULT_RECORD_ROOT,
        output_path=None,
        object_name=None,
        anomaly_type=None,
        max_normal=5000,
        max_abnormal=5000,
        random_seed=0):
    groups = load_residual_feature_groups(
        input_path,
        object_name=object_name,
        anomaly_type=anomaly_type,
        max_normal=max_normal,
        max_abnormal=max_abnormal,
        random_seed=random_seed,
    )
    normal_features, abnormal_features = _pca_2d(groups)

    if output_path is None:
        output_dir = input_path if os.path.isdir(input_path) else os.path.dirname(input_path)
        name_parts = [part for part in (object_name, anomaly_type) if part]
        output_name = "_".join(_safe_name(part) for part in name_parts) if name_parts else "all"
        output_path = os.path.join(output_dir, f"residual_feature_only_scatter_{output_name}.pdf")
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
        "axes.titlesize": 14,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
    })

    normal_color = "#2563EB"
    abnormal_color = "#EF4444"
    fig, ax = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
    if abnormal_features.size > 0:
        ax.scatter(
            abnormal_features[:, 0],
            abnormal_features[:, 1],
            s=13,
            c=abnormal_color,
            alpha=0.36,
            linewidths=0,
            label=f"Abnormal Residual Features (n={abnormal_features.shape[0]:,})",
            zorder=2,
        )
    if normal_features.size > 0:
        ax.scatter(
            normal_features[:, 0],
            normal_features[:, 1],
            s=10,
            c=normal_color,
            alpha=0.22,
            linewidths=0,
            label=f"Normal Residual Features (n={normal_features.shape[0]:,})",
            zorder=3,
        )
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(color="#CBD5E1", linewidth=0.8, alpha=0.42)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95, loc="best")
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot 2D residual feature scatter using PCA.")
    parser.add_argument("--input", default=DEFAULT_RECORD_ROOT, help="A .npz record file or a directory containing residual feature records.")
    parser.add_argument("--output", default=None, help="Output PDF path. Defaults to residual_feature_only_scatter_<filter>.pdf under input directory.")
    parser.add_argument("--object", default=None, help="Only plot this object/category, for example bottle.")
    parser.add_argument("--anomaly-type", default=None, help="Only plot this anomaly type, for example good or scratch.")
    parser.add_argument("--max-normal", type=int, default=5000, help="Maximum normal residual feature points to plot.")
    parser.add_argument("--max-abnormal", type=int, default=5000, help="Maximum abnormal residual feature points to plot.")
    parser.add_argument("--random-seed", type=int, default=0, help="Random seed used when subsampling points.")
    args = parser.parse_args()

    output_path = plot_residual_feature_scatter(
        input_path=args.input,
        output_path=args.output,
        object_name=args.object,
        anomaly_type=args.anomaly_type,
        max_normal=args.max_normal,
        max_abnormal=args.max_abnormal,
        random_seed=args.random_seed,
    )
    print(f"Saved scatter plot to {output_path}")


if __name__ == "__main__":
    main()
