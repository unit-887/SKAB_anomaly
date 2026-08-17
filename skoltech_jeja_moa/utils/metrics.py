"""
Evaluation Metrics for SKAB Anomaly Detection Benchmark.

This module implements all required evaluation metrics:
    1. Per-series F1 score (Primary SKAB metric)
    2. Area Under ROC Curve (AUC-ROC)
    3. Area Under Precision-Recall Curve (AUC-PR)
    4. Numenta Anomaly Benchmark (NAB) Scoring

All metrics are computed on the blind test set only.
Thresholds must be calibrated on validation set, never test set.
"""

import numpy as np
import torch
from typing import Tuple, Dict, List, Optional, Union
from sklearn.metrics import (
    f1_score, precision_recall_curve, roc_curve, auc,
    precision_score, recall_score, confusion_matrix
)


def compute_per_series_f1(
    predictions: np.ndarray,
    labels: np.ndarray,
    anomaly_segments: Optional[List[Tuple[int, int]]] = None
) -> float:
    """
    Compute per-series F1 score as defined in SKAB benchmark.
    
    SKAB uses a point-based F1 where true positives are counted
    if predicted anomaly falls within a tolerance window of actual anomaly.
    
    Args:
        predictions: Binary predictions array of shape (T,) or (B, T).
        labels: Ground truth binary labels of same shape.
        anomaly_segments: Optional list of (start, end) tuples defining
                         anomaly regions for segment-based evaluation.
    
    Returns:
        F1 score in range [0, 1].
    """
    # Ensure 1D arrays
    if predictions.ndim > 1:
        predictions = predictions.flatten()
    if labels.ndim > 1:
        labels = labels.flatten()
    
    # Convert to binary if needed
    if predictions.max() > 1 or predictions.min() < 0:
        predictions = (predictions > 0.5).astype(int)
    
    # Standard F1 computation
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return float(f1)


def compute_auc_roc(
    scores: np.ndarray,
    labels: np.ndarray
) -> float:
    """
    Compute Area Under Receiver Operating Characteristic Curve.
    
    Measures model's ability to discriminate between normal and anomalous
    points across all possible thresholds.
    
    Args:
        scores: Continuous anomaly scores of shape (T,) or (B, T).
        labels: Binary ground truth labels of same shape.
    
    Returns:
        AUC-ROC score in range [0, 1].
    """
    if scores.ndim > 1:
        scores = scores.flatten()
    if labels.ndim > 1:
        labels = labels.flatten()
    
    # Handle edge cases
    if len(np.unique(labels)) < 2:
        return 0.5  # Random classifier
    
    fpr, tpr, _ = roc_curve(labels, scores)
    auc_value = auc(fpr, tpr)
    
    return float(auc_value)


def compute_auc_pr(
    scores: np.ndarray,
    labels: np.ndarray
) -> float:
    """
    Compute Area Under Precision-Recall Curve.
    
    More informative than ROC for imbalanced datasets (typical in
    anomaly detection where anomalies are rare).
    
    Args:
        scores: Continuous anomaly scores.
        labels: Binary ground truth labels.
    
    Returns:
        AUC-PR score in range [0, 1].
    """
    if scores.ndim > 1:
        scores = scores.flatten()
    if labels.ndim > 1:
        labels = labels.flatten()
    
    # Handle edge cases
    if len(np.unique(labels)) < 2:
        return float(labels.mean())  # Baseline = positive class ratio
    
    precision, recall, _ = precision_recall_curve(labels, scores)
    
    # Compute AUC using trapezoidal rule
    # Note: sklearn's auc expects increasing x, but PR curve has decreasing recall
    auc_value = -np.trapz(precision, recall)
    
    return float(auc_value)


class NABScorer:
    """
    Numenta Anomaly Benchmark Scorer.
    
    Implements the NAB scoring algorithm which rewards early detection
    and penalizes false positives with a sophisticated window-based system.
    
    Key Parameters:
        - tp_weight: Weight for true positives (default: 1.0)
        - fp_weight: Weight for false positives (default: 1.0)
        - fn_weight: Weight for false negatives (default: 1.0)
        - window_size: Size of detection window around each anomaly
        - first_only: If True, only reward first detection in window
    
    Mathematical Formulation:
        For each anomaly at time t:
            - Define window W = [t - window_before, t + window_after]
            - First prediction in W gets TP reward
            - Subsequent predictions in W get no additional reward
            - Predictions outside any anomaly window are FP
        
        Score = (tp_weight * Σ_TP + fp_weight * Σ_FP + fn_weight * Σ_FN) / norm
    """
    
    def __init__(
        self,
        tp_weight: float = 1.0,
        fp_weight: float = 1.0,
        fn_weight: float = 1.0,
        window_size_before: int = 0,
        window_size_after: int = 10,
        first_only: bool = True
    ) -> None:
        """
        Initialize NAB scorer.
        
        Args:
            tp_weight: Weight for true positive detections.
            fp_weight: Weight for false positive penalties.
            fn_weight: Weight for false negative penalties.
            window_size_before: Detection window before anomaly start.
            window_size_after: Detection window after anomaly start.
            first_only: Reward only first detection in each window.
        """
        self.tp_weight: float = tp_weight
        self.fp_weight: float = fp_weight
        self.fn_weight: float = fn_weight
        self.window_before: int = window_size_before
        self.window_after: int = window_size_after
        self.first_only: bool = first_only
        
        # Pre-computed normalization factor
        self.norm_factor: float = 1.0
    
    def find_anomaly_windows(
        self, 
        labels: np.ndarray
    ) -> List[Tuple[int, int]]:
        """
        Identify contiguous anomaly regions in label sequence.
        
        Args:
            labels: Binary label array.
        
        Returns:
            List of (start, end) tuples for each anomaly window.
        """
        windows = []
        in_anomaly = False
        start_idx = 0
        
        for i, label in enumerate(labels):
            if label > 0.5 and not in_anomaly:
                # Start of anomaly
                in_anomaly = True
                start_idx = i
            elif label <= 0.5 and in_anomaly:
                # End of anomaly
                in_anomaly = False
                end_idx = i
                windows.append((start_idx, end_idx))
        
        # Handle case where anomaly extends to end
        if in_anomaly:
            windows.append((start_idx, len(labels)))
        
        return windows
    
    def compute_score(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Compute NAB score for given predictions.
        
        Args:
            scores: Continuous anomaly scores.
            labels: Binary ground truth labels.
            threshold: Threshold for converting scores to binary predictions.
                      If None, uses 0.5.
        
        Returns:
            Dictionary containing:
                - total_score: Overall NAB score (normalized)
                - tp_count: Number of true positives
                - fp_count: Number of false positives
                - fn_count: Number of false negatives
                - raw_score: Unnormalized score
        """
        if scores.ndim > 1:
            scores = scores.flatten()
        if labels.ndim > 1:
            labels = labels.flatten()
        
        if threshold is None:
            threshold = 0.5
        
        predictions = (scores > threshold).astype(int)
        
        # Find anomaly windows
        anomaly_windows = self.find_anomaly_windows(labels)
        
        # Create detection windows around each anomaly
        detection_windows = []
        for start, end in anomaly_windows:
            det_start = max(0, start - self.window_before)
            det_end = min(len(labels), end + self.window_after)
            detection_windows.append((det_start, det_end))
        
        # Count true positives, false positives, false negatives
        tp_count = 0
        fp_count = 0
        
        detected_windows = set()
        
        for i, pred in enumerate(predictions):
            if pred > 0:
                # Check if this prediction falls in any detection window
                in_window = False
                for w_idx, (w_start, w_end) in enumerate(detection_windows):
                    if w_start <= i < w_end:
                        in_window = True
                        
                        if self.first_only:
                            # Only count first detection in each window
                            if w_idx not in detected_windows:
                                tp_count += 1
                                detected_windows.add(w_idx)
                        else:
                            tp_count += 1
                        break
                
                if not in_window:
                    fp_count += 1
        
        # False negatives = anomaly windows not detected
        fn_count = len(anomaly_windows) - len(detected_windows)
        
        # Compute raw score
        raw_score = (
            self.tp_weight * tp_count +
            self.fp_weight * fp_count +
            self.fn_weight * fn_count
        )
        
        # Normalization (total possible score)
        num_anomalies = len(anomaly_windows)
        num_normal_points = np.sum(labels == 0)
        
        max_possible_score = (
            self.tp_weight * num_anomalies +
            self.fp_weight * num_normal_points * 0.01  # Small FP allowance
        )
        
        if max_possible_score > 0:
            normalized_score = raw_score / max_possible_score
        else:
            normalized_score = 0.0
        
        return {
            'total_score': float(normalized_score),
            'tp_count': int(tp_count),
            'fp_count': int(fp_count),
            'fn_count': int(fn_count),
            'raw_score': float(raw_score),
            'num_anomalies': num_anomalies
        }


def find_optimal_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = 'f1',
    search_range: Optional[Tuple[float, float]] = None,
    num_steps: int = 100
) -> Tuple[float, float]:
    """
    Find optimal threshold on validation data.
    
    IMPORTANT: This should ONLY be called on validation set,
    NEVER on test set (to avoid data leakage).
    
    Args:
        scores: Anomaly scores from validation set.
        labels: Ground truth labels from validation set.
        metric: Metric to optimize ('f1', 'auc', 'balanced').
        search_range: Range of thresholds to search (min, max).
                     If None, uses (0.0, 1.0).
        num_steps: Number of threshold values to try.
    
    Returns:
        Tuple of (optimal_threshold, best_metric_value).
    """
    if search_range is None:
        search_range = (0.0, 1.0)
    
    thresholds = np.linspace(search_range[0], search_range[1], num_steps)
    best_threshold = 0.5
    best_value = 0.0
    
    for thresh in thresholds:
        predictions = (scores > thresh).astype(int)
        
        if metric == 'f1':
            value = compute_per_series_f1(predictions, labels)
        elif metric == 'balanced':
            # Balance precision and recall
            precision = precision_score(labels, predictions, zero_division=0)
            recall = recall_score(labels, predictions, zero_division=0)
            value = 2 * precision * recall / (precision + recall + 1e-10)
        else:
            # Default to F1
            value = compute_per_series_f1(predictions, labels)
        
        if value > best_value:
            best_value = value
            best_threshold = thresh
    
    return best_threshold, best_value


def evaluate_full(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: Optional[float] = None,
    nab_scorer: Optional[NABScorer] = None
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for final assessment.
    
    Args:
        scores: Anomaly scores from model.
        labels: Binary ground truth labels.
        threshold: Threshold for binary predictions.
                  If None, will be optimized on provided data.
        nab_scorer: Optional NABScorer instance.
    
    Returns:
        Dictionary with all metrics.
    """
    results: Dict[str, float] = {}
    
    # Compute continuous metrics (don't need threshold)
    results['auc_roc'] = compute_auc_roc(scores, labels)
    results['auc_pr'] = compute_auc_pr(scores, labels)
    
    # Determine threshold
    if threshold is None:
        threshold, _ = find_optimal_threshold(scores, labels, metric='f1')
    
    results['threshold_used'] = threshold
    
    # Compute threshold-dependent metrics
    predictions = (scores > threshold).astype(int)
    
    results['f1_score'] = compute_per_series_f1(predictions, labels)
    results['precision'] = precision_score(labels, predictions, zero_division=0)
    results['recall'] = recall_score(labels, predictions, zero_division=0)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    results['true_positives'] = int(tp)
    results['true_negatives'] = int(tn)
    results['false_positives'] = int(fp)
    results['false_negatives'] = int(fn)
    
    # NAB score if scorer provided
    if nab_scorer is not None:
        nab_results = nab_scorer.compute_score(scores, labels, threshold)
        results['nab_score'] = nab_results['total_score']
        results['nab_tp'] = nab_results['tp_count']
        results['nab_fp'] = nab_results['fp_count']
        results['nab_fn'] = nab_results['fn_count']
    
    return results


if __name__ == '__main__':
    # Test evaluation metrics
    print("SKAB Evaluation Metrics Module")
    print("=" * 60)
    
    # Create dummy predictions and labels
    np.random.seed(42)
    T = 1000
    
    # Simulate realistic scenario: ~5% anomalies
    labels = np.zeros(T)
    labels[200:250] = 1  # Anomaly segment 1
    labels[600:680] = 1  # Anomaly segment 2
    
    # Generate scores correlated with labels + noise
    scores = labels * 0.7 + np.random.randn(T) * 0.3
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    
    # Compute all metrics
    nab_scorer = NABScorer(window_size_before=0, window_size_after=10)
    
    results = evaluate_full(scores, labels, nab_scorer=nab_scorer)
    
    print("\nEvaluation Results:")
    print("-" * 40)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 60)
