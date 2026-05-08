from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def multilabel_metrics(y_true, y_score, threshold: float = 0.5) -> Dict[str, object]:
    y_true = np.asarray(y_true).astype(np.float32)
    y_score = np.asarray(y_score).astype(np.float32)
    threshold_array = np.asarray(threshold, dtype=np.float32)
    if threshold_array.ndim == 0:
        y_pred = (y_score >= float(threshold_array)).astype(np.int32)
        thresholds = [float(threshold_array)] * y_true.shape[1]
    else:
        y_pred = (y_score >= threshold_array.reshape(1, -1)).astype(np.int32)
        thresholds = threshold_array.astype(float).tolist()

    per_class_ap: List[float] = []
    per_class_auc: List[float] = []
    per_class_f1: List[float] = []

    for class_idx in range(y_true.shape[1]):
        true_col = y_true[:, class_idx]
        score_col = y_score[:, class_idx]
        pred_col = y_pred[:, class_idx]

        try:
            per_class_ap.append(float(average_precision_score(true_col, score_col)))
        except ValueError:
            per_class_ap.append(float("nan"))

        try:
            per_class_auc.append(float(roc_auc_score(true_col, score_col)))
        except ValueError:
            per_class_auc.append(float("nan"))

        per_class_f1.append(float(f1_score(true_col, pred_col, zero_division=0)))

    return {
        "mAP": float(np.nanmean(per_class_ap)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "mean_auc": float(np.nanmean(per_class_auc)),
        "per_class_ap": per_class_ap,
        "per_class_auc": per_class_auc,
        "per_class_f1": per_class_f1,
        "thresholds": thresholds,
    }


def find_best_f1_thresholds(
    y_true,
    y_score,
    num_thresholds: int = 99,
    min_threshold: float = 0.01,
    max_threshold: float = 0.99,
) -> List[float]:
    y_true = np.asarray(y_true).astype(np.float32)
    y_score = np.asarray(y_score).astype(np.float32)
    candidates = np.linspace(min_threshold, max_threshold, num_thresholds)
    best_thresholds: List[float] = []

    for class_idx in range(y_true.shape[1]):
        true_col = y_true[:, class_idx]
        score_col = y_score[:, class_idx]
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in candidates:
            pred_col = (score_col >= threshold).astype(np.int32)
            score = f1_score(true_col, pred_col, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)
        best_thresholds.append(best_threshold)

    return best_thresholds
