import argparse
import os

import numpy as np


DEFAULT_RECORD_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "query_reference_feature_records")


def _safe_name(value):
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-=")
    return "".join(ch if ch in allowed else "_" for ch in str(value))


def _record_base_dir(plots_dir, seed, root_dir=None):
    root_dir = root_dir or DEFAULT_RECORD_ROOT
    abs_plots_dir = os.path.normpath(os.path.abspath(plots_dir))
    parts = abs_plots_dir.split(os.sep)
    if "results" in parts:
        parts = parts[parts.index("results") + 1:]
    else:
        parts = [os.path.basename(abs_plots_dir)]
    parts = [_safe_name(part) for part in parts if part]
    return os.path.join(root_dir, *parts, f"seed={seed}")


def _record_dir(plots_dir, seed, object_name, anomaly_type, root_dir=None):
    return os.path.join(_record_base_dir(plots_dir, seed, root_dir=root_dir), _safe_name(object_name), _safe_name(anomaly_type))


def get_query_feature_record_dir(plots_dir, seed, object_name, root_dir=None):
    return os.path.join(_record_base_dir(plots_dir, seed, root_dir=root_dir), _safe_name(object_name))


def query_feature_records_exist(plots_dir, seed, object_names, root_dir=None):
    for object_name in object_names:
        object_dir = get_query_feature_record_dir(plots_dir, seed, object_name, root_dir=root_dir)
        if not os.path.isdir(object_dir) or not any(_iter_record_files(object_dir)):
            return False
    return True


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


def save_query_feature_record(
        plots_dir,
        seed,
        object_name,
        anomaly_type,
        sample_name,
        sample_path,
        query_features,
        mask,
        root_dir=None):
    query_features = _to_2d_features(query_features, "query_features")
    mask = _to_1d_mask(mask)
    if query_features.shape[0] != mask.shape[0]:
        raise ValueError(f"query feature count and mask length differ: {query_features.shape[0]} vs {mask.shape[0]}")

    output_dir = _record_dir(plots_dir, seed, object_name, anomaly_type, root_dir=root_dir)
    os.makedirs(output_dir, exist_ok=True)
    sample_stem = os.path.splitext(os.path.basename(sample_name))[0]
    output_path = os.path.join(output_dir, f"{_safe_name(sample_stem)}.npz")

    np.savez_compressed(
        output_path,
        query_features=query_features,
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


def _finite_rows(values):
    if values.size == 0:
        return values
    return values[np.all(np.isfinite(values), axis=1)]


def _concat_or_empty(parts, feature_dim):
    if parts:
        return np.concatenate(parts, axis=0)
    return np.empty((0, feature_dim), dtype=np.float32)


def load_query_feature_groups(
        input_path,
        object_name=None,
        anomaly_type=None,
        max_query_normal=5000,
        max_query_abnormal=5000,
        random_seed=0):
    query_normal_features = []
    query_abnormal_features = []
    available_objects = set()
    available_anomaly_types = set()
    feature_dim = None
    record_files = sorted(_iter_record_files(input_path))
    if not record_files:
        raise FileNotFoundError(f"No .npz query feature records found under {input_path}")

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

            query = np.asarray(data["query_features"], dtype=np.float32)
            masks = np.asarray(data["masks"]).reshape(-1) > 0
            if query.shape[0] != masks.shape[0]:
                raise ValueError(f"query feature count and mask length differ in {record_file}")

            feature_dim = query.shape[1]
            query_normal_features.append(query[~masks])
            query_abnormal_features.append(query[masks])

    if feature_dim is None:
        raise ValueError(
            "No query feature records matched the requested filters. "
            f"Requested object={object_name}, anomaly_type={anomaly_type}. "
            f"Available objects={sorted(available_objects)}, "
            f"available anomaly types={sorted(available_anomaly_types)}"
        )

    query_normal_features = _concat_or_empty(query_normal_features, feature_dim)
    query_abnormal_features = _concat_or_empty(query_abnormal_features, feature_dim)

    rng = np.random.default_rng(random_seed)
    query_normal_features = _sample_rows(query_normal_features, max_query_normal, rng)
    query_abnormal_features = _sample_rows(query_abnormal_features, max_query_abnormal, rng)
    return query_normal_features, query_abnormal_features


def _pca_2d(groups):
    groups = [_finite_rows(group.astype(np.float32)) for group in groups]
    non_empty = [group for group in groups if group.size > 0]
    if not non_empty:
        raise ValueError("No features found to project")

    all_features = np.concatenate(non_empty, axis=0).astype(np.float32)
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


def plot_query_feature_scatter(
        input_path=DEFAULT_RECORD_ROOT,
        output_path=None,
        object_name=None,
        anomaly_type=None,
        max_query_normal=5000,
        max_query_abnormal=5000,
        random_seed=0):
    query_normal, query_abnormal = _pca_2d(load_query_feature_groups(
        input_path,
        object_name=object_name,
        anomaly_type=anomaly_type,
        max_query_normal=max_query_normal,
        max_query_abnormal=max_query_abnormal,
        random_seed=random_seed,
    ))

    if output_path is None:
        output_dir = input_path if os.path.isdir(input_path) else os.path.dirname(input_path)
        name_parts = [part for part in (object_name, anomaly_type) if part]
        output_name = "_".join(_safe_name(part) for part in name_parts) if name_parts else "all"
        output_path = os.path.join(output_dir, f"query_feature_scatter_{output_name}.pdf")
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

    fig, ax = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
    if query_abnormal.size > 0:
        ax.scatter(
            query_abnormal[:, 0],
            query_abnormal[:, 1],
            s=13,
            c="#EF4444",
            alpha=0.42,
            linewidths=0,
            label=f"Query Abnormal Features (n={query_abnormal.shape[0]:,})",
            zorder=2,
        )
    if query_normal.size > 0:
        ax.scatter(
            query_normal[:, 0],
            query_normal[:, 1],
            s=10,
            c="#2563EB",
            alpha=0.30,
            linewidths=0,
            label=f"Query Normal Features (n={query_normal.shape[0]:,})",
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
    parser = argparse.ArgumentParser(description="Plot 2D query feature scatter using PCA (normal vs abnormal).")
    parser.add_argument("--input", default=DEFAULT_RECORD_ROOT, help="A .npz record file or a directory containing query feature records.")
    parser.add_argument("--output", default=None, help="Output PDF path. Defaults to query_feature_scatter_<filter>.pdf under input directory.")
    parser.add_argument("--object", default=None, help="Only plot this object/category, for example bottle or candle.")
    parser.add_argument("--anomaly-type", default=None, help="Only plot this anomaly type, for example good or scratch.")
    parser.add_argument("--max-query-normal", type=int, default=5000, help="Maximum query normal feature points to plot.")
    parser.add_argument("--max-query-abnormal", type=int, default=5000, help="Maximum query abnormal feature points to plot.")
    parser.add_argument("--random-seed", type=int, default=0, help="Random seed used when subsampling points.")
    args = parser.parse_args()

    output_path = plot_query_feature_scatter(
        input_path=args.input,
        output_path=args.output,
        object_name=args.object,
        anomaly_type=args.anomaly_type,
        max_query_normal=args.max_query_normal,
        max_query_abnormal=args.max_query_abnormal,
        random_seed=args.random_seed,
    )
    print(f"Saved scatter plot to {output_path}")


if __name__ == "__main__":
    main()
