import os
import re
import json
import numpy as np


def aggregate_seed_metrics(results_dir):
    """
    Read all metrics_seed=<seed>.json files from results_dir,
    compute mean and sample standard deviation across seeds
    for every metric, and write a summary to mean_std_metrics.json.

    Only processes files matching the pattern ``metrics_seed=<int>.json``.
    If fewer than 2 seed files are found, only the mean is reported
    (std is set to 0.0).
    """
    seed_files = sorted([
        f for f in os.listdir(results_dir)
        if re.match(r'^metrics_seed=\d+\.json$', f)
    ])

    if not seed_files:
        print(f"[aggregate_seeds] No metrics_seed=*.json files found in {results_dir}")
        return

    # Load all seed data
    all_data = []
    for fname in seed_files:
        path = os.path.join(results_dir, fname)
        with open(path) as f:
            all_data.append(json.load(f))

    # Collect per-seed mean keys (keys whose value is a scalar)
    mean_keys = sorted([
        k for k in all_data[0]
        if isinstance(all_data[0][k], (int, float))
    ])

    # Collect object names (keys whose value is a dict)
    object_names = sorted([
        k for k in all_data[0]
        if isinstance(all_data[0][k], dict)
    ])

    num_seeds = len(all_data)
    aggregate = {'_num_seeds': num_seeds, '_seed_files': seed_files}

    # --- Per-object metrics ---
    for obj in object_names:
        # Skip keys that are not actually per-object (all seed files have same structure)
        if obj.startswith('_'):
            continue
        aggregate[obj] = {}
        obj_metrics = sorted(all_data[0][obj].keys())
        for metric in obj_metrics:
            vals = [data[obj][metric] for data in all_data]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if num_seeds >= 2 else 0.0
            aggregate[obj][metric] = {
                'mean': round(mean_v, 6),
                'std': round(std_v, 6),
            }

    # --- Cross-seed mean ± std for each per-seed mean key ---
    for key in mean_keys:
        vals = [data[key] for data in all_data]
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if num_seeds >= 2 else 0.0
        aggregate[key] = {
            'mean': round(mean_v, 6),
            'std': round(std_v, 6),
        }

    # Write output
    output_path = os.path.join(results_dir, 'mean_std_metrics.json')
    with open(output_path, 'w') as f:
        json.dump(aggregate, f, indent=4)

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"Aggregated {num_seeds} seed(s)  ->  {output_path}")
    print(f"{'=' * 60}")
    for key in mean_keys:
        if key.startswith('mean_'):
            entry = aggregate[key]
            print(f"  {key}:  {entry['mean']:.4f}  ±  {entry['std']:.4f}")
    if not mean_keys:
        for obj in object_names:
            for metric in aggregate[obj]:
                entry = aggregate[obj][metric]
                print(f"  {obj}/{metric}:  {entry['mean']:.4f}  ±  {entry['std']:.4f}")
    print(f"{'=' * 60}\n")
