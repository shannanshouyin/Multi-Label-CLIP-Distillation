from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def get_targets_array(dataset, labels: Iterable[str]) -> np.ndarray:
    labels = list(labels)
    return dataset.data[labels].astype("float32").to_numpy()


def compute_pos_weight(
    dataset,
    labels: Iterable[str],
    clip_max: Optional[float] = None,
) -> torch.Tensor:
    targets = get_targets_array(dataset, labels)
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    pos_weight = negatives / np.maximum(positives, 1.0)
    pos_weight = np.maximum(pos_weight, 1.0)
    if clip_max is not None and clip_max > 0:
        pos_weight = np.minimum(pos_weight, clip_max)
    return torch.tensor(pos_weight, dtype=torch.float32)


def make_weighted_sampler(
    dataset,
    labels: Iterable[str],
    negative_sample_weight: float = 0.2,
    sample_weight_clip_max: Optional[float] = None,
) -> WeightedRandomSampler:
    targets = get_targets_array(dataset, labels)
    positives = targets.sum(axis=0)
    negatives = targets.shape[0] - positives
    class_weight = negatives / np.maximum(positives, 1.0)
    class_weight = np.maximum(class_weight, 1.0)
    if sample_weight_clip_max is not None and sample_weight_clip_max > 0:
        class_weight = np.minimum(class_weight, sample_weight_clip_max)

    sample_weights = (targets * class_weight.reshape(1, -1)).sum(axis=1)
    all_negative = targets.sum(axis=1) == 0
    sample_weights[all_negative] = negative_sample_weight
    sample_weights = np.maximum(sample_weights, 1e-6)

    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def describe_label_distribution(dataset, labels: Iterable[str]) -> dict:
    targets = get_targets_array(dataset, labels)
    positives = targets.sum(axis=0).astype(int)
    negatives = (targets.shape[0] - positives).astype(int)
    all_negative = int((targets.sum(axis=1) == 0).sum())
    return {
        "num_samples": int(targets.shape[0]),
        "positive_counts": {label: int(count) for label, count in zip(labels, positives)},
        "negative_counts": {label: int(count) for label, count in zip(labels, negatives)},
        "all_negative_count": all_negative,
    }


def build_pos_weight_from_config(config, dataset, labels, device) -> Optional[torch.Tensor]:
    if not bool(config.get("use_pos_weight", False)):
        return None
    pos_weight = compute_pos_weight(
        dataset,
        labels,
        clip_max=float(config.get("pos_weight_clip_max", 0) or 0),
    ).to(device)
    print(f"Using BCE pos_weight: {pos_weight.detach().cpu().tolist()}")
    return pos_weight


def build_sampler_from_config(config, dataset, labels):
    if not bool(config.get("use_weighted_sampler", False)):
        return None
    sampler = make_weighted_sampler(
        dataset,
        labels,
        negative_sample_weight=float(config.get("negative_sample_weight", 0.2)),
        sample_weight_clip_max=float(config.get("sample_weight_clip_max", 0) or 0),
    )
    print("Using WeightedRandomSampler for class imbalance.")
    return sampler
