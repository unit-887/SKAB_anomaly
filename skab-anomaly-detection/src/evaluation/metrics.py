"""Evaluation metrics for anomaly detection.

Implements comprehensive metrics: F1, Precision, Recall, AUROC, AUPRC,
FAR, MAR, Range-based F1, NAB score, and detection delay statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """Container for evaluation metrics."""

    # Point-wise metrics
    precision: float
    recall: float
    f1: float
    auroc: float
    auprc: float
    balanced_accuracy: float

    # Industrial metrics
    far: float  # False alarm rate
    mar: float  # Missed alarm rate

    # Event-level metrics
    range_f1: float
    detection_delay_mean: float
    detection_delay_median: float
    detection_delay_p90: float
    detection_delay_p95: float

    # NAB scores
    nab_standard: float
    nab_lowfp: float
    nab_lowfn: float

    # Confidence intervals (optional)
    f1_ci_lower: Optional[float] = None
    f1_ci_upper: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "auroc": self.auroc,
            "auprc": self.auprc,
            "balanced_accuracy": self.balanced_accuracy,
            "far": self.far,
            "mar": self.mar,
            "range_f1": self.range_f1,
            "detection_delay_mean": self.detection_delay_mean,
            "detection_delay_median": self.detection_delay_median,
            "detection_delay_p90": self.detection_delay_p90,
            "detection_delay_p95": self.detection_delay_p95,
            "nab_standard": self.nab_standard,
            "nab_lowfp": self.nab_lowfp,
            "nab_lowfn": self.nab_lowfn,
            "f1_ci_lower": self.f1_ci_lower if self.f1_ci_lower else 0.0,
            "f1_ci_upper": self.f1_ci_upper if self.f1_ci_upper else 0.0,
        }


def compute_point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute point-wise classification metrics.

    Args:
        y_true: Ground truth binary labels (N,).
        y_pred: Predicted binary labels (N,).
        y_scores: Predicted anomaly scores (N,) for AUROC/AUPRC.

    Returns:
        Dictionary of point-wise metrics.
    """
    # Ensure binary
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # Basic metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    # Confusion matrix
    tn, fp, fn, tp = sk_confusion_matrix(y_true, y_pred).ravel()

    # FAR = FP / (FP + TN)
    far = fp / max(fp + tn, 1)

    # MAR = FN / (FN + TP)
    mar = fn / max(fn + tp, 1)

    # AUROC and AUPRC
    auroc = 0.5
    auprc = float(np.mean(y_true)) if y_scores is None else 0.5

    if y_scores is not None and len(np.unique(y_true)) > 1:
        auroc = roc_auc_score(y_true, y_scores)
        auprc = average_precision_score(y_true, y_scores)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "balanced_accuracy": balanced_acc,
        "far": far,
        "mar": mar,
        "auroc": auroc,
        "auprc": auprc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def find_anomaly_ranges(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous anomaly ranges in label sequence.

    Args:
        labels: Binary label array.

    Returns:
        List of (start_idx, end_idx) tuples for each anomaly range.
    """
    ranges = []
    in_anomaly = False
    start_idx = -1

    for i, label in enumerate(labels):
        if label == 1 and not in_anomaly:
            in_anomaly = True
            start_idx = i
        elif label == 0 and in_anomaly:
            in_anomaly = False
            ranges.append((start_idx, i - 1))

    # Handle case where anomaly extends to end
    if in_anomaly:
        ranges.append((start_idx, len(labels) - 1))

    return ranges


def compute_range_based_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.5,
    beta: float = 2.0,
) -> Tuple[float, Dict[str, Any]]:
    """Compute range-based F1 score for anomaly detection.

    This metric evaluates event-level detection rather than point-wise.
    A predicted anomaly range is considered a true positive if it overlaps
    with a ground truth anomaly range.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        alpha: Weight for existence reward (0-1).
        beta: Weight for overlap reward vs existence.

    Returns:
        Tuple of (range_f1_score, details_dict).
    """
    gt_ranges = find_anomaly_ranges(y_true)
    pred_ranges = find_anomaly_ranges(y_pred)

    if not gt_ranges:
        # No anomalies in ground truth
        if not pred_ranges:
            return 1.0, {"tp": 0, "fp": 0, "fn": 0}
        else:
            # All predictions are false positives
            return 0.0, {"tp": 0, "fp": len(pred_ranges), "fn": 0}

    if not pred_ranges:
        # No predictions but there are anomalies
        return 0.0, {"tp": 0, "fp": 0, "fn": len(gt_ranges)}

    # Match predictions to ground truth
    tp = 0
    fp = 0
    total_existence_reward = 0.0
    total_overlap_reward = 0.0

    used_pred = set()

    for gt_start, gt_end in gt_ranges:
        best_overlap = 0.0
        best_pred_idx = -1

        for pred_idx, (pred_start, pred_end) in enumerate(pred_ranges):
            if pred_idx in used_pred:
                continue

            # Check overlap
            overlap_start = max(gt_start, pred_start)
            overlap_end = min(gt_end, pred_end)

            if overlap_start <= overlap_end:
                # There is overlap
                overlap_len = overlap_end - overlap_start + 1
                gt_len = gt_end - gt_start + 1
                pred_len = pred_end - pred_start + 1

                # Overlap ratio relative to ground truth
                overlap_ratio = overlap_len / gt_len

                if overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_pred_idx = pred_idx

        if best_pred_idx >= 0:
            tp += 1
            used_pred.add(best_pred_idx)

            # Existence reward: 1 if any overlap
            existence_reward = 1.0

            # Overlap reward: proportion of GT covered
            overlap_reward = best_overlap

            # Combined reward
            combined_reward = alpha * existence_reward + (1 - alpha) * overlap_reward
            total_existence_reward += existence_reward
            total_overlap_reward += overlap_reward

    # Unmatched predictions are false positives
    fp = len(pred_ranges) - len(used_pred)

    # Unmatched ground truth are false negatives (already counted via tp)
    fn = len(gt_ranges) - tp

    # Compute precision and recall
    precision = tp / max(tp + fp, 1)

    # Recall with reward weighting
    if len(gt_ranges) > 0:
        avg_existence = total_existence_reward / len(gt_ranges)
        avg_overlap = total_overlap_reward / len(gt_ranges)
        recall_reward = alpha * avg_existence + (1 - alpha) * avg_overlap
        recall = recall_reward
    else:
        recall = 1.0

    # F1 score
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    details = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "existence_reward": total_existence_reward / max(len(gt_ranges), 1),
        "overlap_reward": total_overlap_reward / max(len(gt_ranges), 1),
    }

    return f1, details


def compute_detection_delays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    max_delay: int = 100,
) -> Dict[str, float]:
    """Compute detection delay statistics.

    For each ground truth anomaly range, measures how many timesteps
    after the anomaly start the first correct prediction occurs.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels.
        max_delay: Maximum delay to consider (for capping).

    Returns:
        Dictionary with mean, median, p90, p95 delays.
    """
    gt_ranges = find_anomaly_ranges(y_true)
    pred_ranges = find_anomaly_ranges(y_pred)

    delays = []

    for gt_start, gt_end in gt_ranges:
        # Find first prediction that overlaps or comes shortly after
        detected = False

        for pred_start, pred_end in pred_ranges:
            # Check if prediction overlaps or starts within max_delay after gt_start
            if pred_start <= gt_end and pred_start >= gt_start - max_delay:
                # Detection found
                delay = max(0, pred_start - gt_start)
                delay = min(delay, max_delay)  # Cap at max_delay
                delays.append(delay)
                detected = True
                break

        if not detected:
            # Missed detection - assign max delay
            delays.append(max_delay)

    if not delays:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "p95": 0.0,
        }

    delays_arr = np.array(delays)

    return {
        "mean": float(np.mean(delays_arr)),
        "median": float(np.median(delays_arr)),
        "p90": float(np.percentile(delays_arr, 90)),
        "p95": float(np.percentile(delays_arr, 95)),
    }


def compute_nab_score(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
    profile: str = "standard",
) -> float:
    """Compute NAB (Numenta Anomaly Benchmark) score.

    Uses different profiles: standard, low_false_positives, low_false_negatives.

    Args:
        y_true: Ground truth binary labels.
        y_scores: Anomaly scores (higher = more anomalous).
        threshold: Decision threshold.
        profile: Scoring profile ('standard', 'lowfp', 'lowfn').

    Returns:
        NAB score (typically between -1 and 1).
    """
    # NAB scoring parameters
    thresholds = {
        "standard": {"tp_weight": 1.0, "fp_weight": 1.0, "fn_weight": 1.0},
        "lowfp": {"tp_weight": 1.0, "fp_weight": 2.0, "fn_weight": 1.0},
        "lowfn": {"tp_weight": 1.0, "fp_weight": 1.0, "fn_weight": 2.0},
    }

    params = thresholds.get(profile, thresholds["standard"])

    # Convert scores to predictions
    y_pred = (y_scores >= threshold).astype(int)

    # Get confusion matrix
    tn, fp, fn, tp = sk_confusion_matrix(y_true, y_pred).ravel()

    # NAB scoring with windowing
    gt_ranges = find_anomaly_ranges(y_true)

    # Reward for true positives (with early detection bonus)
    tp_reward = 0.0
    for gt_start, gt_end in gt_ranges:
        # Check if any prediction in this range
        for i in range(gt_start, min(gt_end + 1, len(y_pred))):
            if y_pred[i] == 1:
                # Early detection bonus
                delay = i - gt_start
                if delay == 0:
                    tp_reward += params["tp_weight"]
                else:
                    tp_reward += params["tp_weight"] * (1 - delay / (gt_end - gt_start + 1))
                break

    # Penalties
    fp_penalty = fp * params["fp_weight"] * 0.1  # Small penalty per FP
    fn_penalty = fn * params["fn_weight"] * 0.5  # Penalty for missed anomalies

    # Total score
    total = tp_reward - fp_penalty - fn_penalty

    # Normalize by number of anomalies
    n_anomalies = len(gt_ranges) if gt_ranges else 1
    normalized_score = total / n_anomalies

    # Clip to reasonable range
    return float(np.clip(normalized_score, -1.0, 1.0))


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_iterations: int = 1000,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval for a metric.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        metric_fn: Function to compute metric (takes y_true, y_pred).
        n_iterations: Number of bootstrap iterations.
        confidence: Confidence level (e.g., 0.95 for 95% CI).

    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    rng = np.random.default_rng(42)
    n = len(y_true)

    bootstrap_scores = []

    for _ in range(n_iterations):
        # Sample with replacement
        indices = rng.choice(n, size=n, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]

        try:
            score = metric_fn(y_true_boot, y_pred_boot)
            bootstrap_scores.append(score)
        except Exception:
            continue

    if not bootstrap_scores:
        return 0.0, 0.0

    # Compute percentiles
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
    upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))

    return float(lower), float(upper)


def evaluate_comprehensive(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
    compute_ci: bool = True,
    n_bootstrap: int = 1000,
) -> MetricsResult:
    """Compute all evaluation metrics.

    Args:
        y_true: Ground truth binary labels.
        y_pred: Predicted binary labels (after thresholding).
        y_scores: Continuous anomaly scores.
        threshold: Threshold used for predictions.
        compute_ci: Whether to compute confidence intervals.
        n_bootstrap: Number of bootstrap iterations.

    Returns:
        MetricsResult dataclass with all metrics.
    """
    # Point-wise metrics
    point_metrics = compute_point_metrics(y_true, y_pred, y_scores)

    # Range-based F1
    range_f1, range_details = compute_range_based_f1(y_true, y_pred)

    # Detection delays
    delays = compute_detection_delays(y_true, y_pred)

    # NAB scores
    nab_standard = compute_nab_score(y_true, y_scores, threshold, "standard")
    nab_lowfp = compute_nab_score(y_true, y_scores, threshold, "lowfp")
    nab_lowfn = compute_nab_score(y_true, y_scores, threshold, "lowfn")

    # Confidence intervals
    f1_ci_lower = None
    f1_ci_upper = None

    if compute_ci:
        f1_ci_lower, f1_ci_upper = bootstrap_confidence_interval(
            y_true, y_pred, lambda yt, yp: f1_score(yt, yp, zero_division=0),
            n_iterations=n_bootstrap,
        )

    return MetricsResult(
        precision=point_metrics["precision"],
        recall=point_metrics["recall"],
        f1=point_metrics["f1"],
        auroc=point_metrics["auroc"],
        auprc=point_metrics["auprc"],
        balanced_accuracy=point_metrics["balanced_accuracy"],
        far=point_metrics["far"],
        mar=point_metrics["mar"],
        range_f1=range_f1,
        detection_delay_mean=delays["mean"],
        detection_delay_median=delays["median"],
        detection_delay_p90=delays["p90"],
        detection_delay_p95=delays["p95"],
        nab_standard=nab_standard,
        nab_lowfp=nab_lowfp,
        nab_lowfn=nab_lowfn,
        f1_ci_lower=f1_ci_lower,
        f1_ci_upper=f1_ci_upper,
    )
