"""Metadata-only scene splits and training-only window sampling weights."""
import os
import re

import numpy as np


def scenario_name(path):
    return next((part for part in os.path.normpath(str(path)).split(os.sep)
                 if part.startswith("data_fault_")), os.path.abspath(str(path)))


def split_groups(grouped, test_ratio, seed):
    if not 0 <= test_ratio < 1:
        raise ValueError("test_ratio must be in [0, 1)")
    rng = np.random.default_rng(seed)
    result, manifests = {"train": {}, "test": {}}, {"train": [], "test": []}
    for kind in sorted(grouped):
        names = sorted(grouped[kind])
        order = rng.permutation(len(names))
        count = min(max(1, int(round(len(names) * test_ratio))), len(names) - 1)
        if test_ratio == 0:
            count = 0
        held = {names[i] for i in order[:count]}
        for name in names:
            split = "test" if name in held else "train"
            result[split].setdefault(kind, []).extend(grouped[kind][name])
            manifests[split].append(name)
    return result, manifests


def scenario_partitions(paths, train_fraction=.8, seed=123):
    """Outer 80/20 split, then reserve 20% of outer-training scenes for validation.

    Build from the complete filename manifest BEFORE a max_files cap. Single-scene
    types stay in training rather than leaking a scene across splits.
    """
    grouped = {}
    for path in paths:
        name = scenario_name(path)
        match = re.search(r"data_fault_(.+?)_node_", name)
        kind = match.group(1) if match else "unlabeled"
        grouped.setdefault(kind, {}).setdefault(name, []).append(path)
    outer, manifest = split_groups(grouped, 1 - float(train_fraction), seed)
    if train_fraction == 1:
        return {"train": manifest["train"], "validation": [], "test": []}
    inner_groups = {}
    for kind, files in outer["train"].items():
        for path in files:
            inner_groups.setdefault(kind, {}).setdefault(scenario_name(path), []).append(path)
    _, inner = split_groups(inner_groups, .2, seed + 1)
    return {"train": inner["train"], "validation": inner["test"], "test": manifest["test"]}


def balanced_window_weights(source_paths, window_facts=None):
    """Preserve type/scene mass; optionally favor scarce observed window patterns.

    Pass training windows only. Quantile boundaries are fitted on these windows;
    no fault labels are inferred from throughput patterns. Relative within-scene
    pattern emphasis is capped at 3x; observed warning examples get at most a
    further 5x boost. Every window retains positive probability.
    """
    from collections import Counter
    scenes = [scenario_name(path) for path in source_paths]
    kinds = {s: (re.search(r"data_fault_(.+?)_node_", s).group(1)
                 if re.search(r"data_fault_(.+?)_node_", s) else "unlabeled") for s in scenes}
    counts = Counter(scenes)
    per_type = Counter(kinds.values())
    weights = np.array([1. / (counts[s] * per_type[kinds[s]]) for s in scenes], dtype=np.float64)
    if window_facts is None:
        return weights
    facts = list(window_facts)
    if len(facts) != len(scenes):
        raise ValueError("Window facts must align with training source paths")
    if not facts:
        return weights
    means = np.array([f['mean_bps'] for f in facts], dtype=np.float64)
    stds = np.array([f['std_bps'] for f in facts], dtype=np.float64)
    if not np.isfinite([means, stds]).all() or (means < 0).any() or (stds < 0).any():
        raise ValueError("Sampling facts must be finite, nonnegative raw measurements")
    variation = stds / np.maximum(means, 1.)
    level_bins = np.searchsorted(np.unique(np.quantile(means, [1/3, 2/3])), means, side='left')
    variation_bins = variation > np.median(variation)
    groups = [(int(level), bool(cv), f['trend'], bool(f['burst']), bool(f['interruption']))
              for level, cv, f in zip(level_bins, variation_bins, facts)]
    scene_indices = {}
    for i, scene in enumerate(scenes):
        scene_indices.setdefault(scene, []).append(i)
    for indices in scene_indices.values():
        group_counts = Counter(groups[i] for i in indices)
        largest = max(group_counts.values())
        factors = np.array([min(3., np.sqrt(largest / group_counts[groups[i]])) for i in indices])
        warnings = np.array([bool(facts[i].get('has_warning', False)) for i in indices])
        if warnings.any() and not warnings.all():
            # Keep rare observed warning examples visible without cloning records.
            share = factors[warnings].sum() / factors.sum()
            boost = min(5., max(1., .25 * (1. - share) / (.75 * share)))
            factors[warnings] *= boost
        weights[indices] *= factors / factors.mean()
    return weights

