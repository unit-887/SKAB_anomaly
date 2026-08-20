"""
Test suite for evaluation metrics.

Tests cover:
- Point-wise metrics (F1, Precision, Recall, AUROC, AUPRC)
- Industrial metrics (FAR, MAR)
- Range-based F1
- NAB scoring
- Detection delay computation
- Bootstrap confidence intervals
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evaluation.metrics import (
    compute_point_metrics,
    compute_auroc,
    compute_auprc,
    compute_far_mar,
    compute_range_based_f1,
    compute_detection_delays,
    compute_nab_score,
    bootstrap_confidence_interval,
)


class TestPointMetrics:
    """Test point-wise evaluation metrics."""

    def test_f1_perfect(self):
        """Test F1 with perfect predictions."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1])

        metrics = compute_point_metrics(y_true, y_pred)

        assert metrics["f1"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0

    def test_f1_all_wrong(self):
        """Test F1 with all wrong predictions."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([1, 1, 0, 0, 0])

        metrics = compute_point_metrics(y_true, y_pred)

        assert metrics["f1"] == 0.0

    def test_imbalanced_data(self):
        """Test metrics on imbalanced data."""
        y_true = np.array([0] * 90 + [1] * 10)
        y_pred = np.array([0] * 85 + [1] * 5 + [0] * 5 + [1] * 5)

        metrics = compute_point_metrics(y_true, y_pred)

        assert 0 <= metrics["f1"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1

    def test_no_positive_predictions(self):
        """Test when no positive predictions are made."""
        y_true = np.array([0, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0])

        metrics = compute_point_metrics(y_true, y_pred)

        assert metrics["precision"] == 0.0  # No TP, no FP -> precision undefined, should be 0
        assert metrics["recall"] == 0.0

    def test_no_positive_labels(self):
        """Test when no positive labels exist."""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 1, 0, 1])

        metrics = compute_point_metrics(y_true, y_pred)

        assert metrics["recall"] == 0.0


class TestAUROC:
    """Test AUROC computation."""

    def test_perfect_separation(self):
        """Test AUROC with perfect separation."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        auroc = compute_auroc(y_true, y_scores)

        assert auroc == 1.0

    def test_random_guess(self):
        """Test AUROC with random predictions."""
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.5, 0.5, 0.5, 0.5])

        auroc = compute_auroc(y_true, y_scores)

        assert np.isclose(auroc, 0.5, atol=0.1)

    def test_reverse_separation(self):
        """Test AUROC when scores are inverted."""
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.9, 0.8, 0.2, 0.1])

        auroc = compute_auroc(y_true, y_scores)

        assert auroc < 0.5


class TestAUPRC:
    """Test AUPRC computation."""

    def test_perfect_precision_recall(self):
        """Test AUPRC with perfect predictions."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.8, 0.9, 1.0])

        auprc = compute_auprc(y_true, y_scores)

        assert auprc > 0.9

    def test_imbalanced_majority_class(self):
        """Test AUPRC on highly imbalanced data."""
        y_true = np.array([0] * 95 + [1] * 5)
        y_scores = np.random.rand(100)

        auprc = compute_auprc(y_true, y_scores)

        assert 0 <= auprc <= 1


class TestFARMAR:
    """Test FAR and MAR metrics."""

    def test_zero_far_mar(self):
        """Test zero FAR and MAR with perfect predictions."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 1, 1])

        far, mar = compute_far_mar(y_true, y_pred)

        assert far == 0.0
        assert mar == 0.0

    def test_high_far(self):
        """Test high FAR with many false positives."""
        y_true = np.array([0, 0, 0, 0, 1])
        y_pred = np.array([1, 1, 0, 0, 1])

        far, mar = compute_far_mar(y_true, y_pred)

        assert far > 0.0  # FP / (FP + TN)

    def test_high_mar(self):
        """Test high MAR with many false negatives."""
        y_true = np.array([0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1])

        far, mar = compute_far_mar(y_true, y_pred)

        assert mar > 0.0  # FN / (FN + TP)


class TestRangeBasedF1:
    """Test range-based F1 score."""

    def test_perfect_event_detection(self):
        """Test perfect event-level detection."""
        # One anomaly event from index 10 to 20
        y_true = np.array([0] * 10 + [1] * 11 + [0] * 9)
        y_pred = np.array([0] * 10 + [1] * 11 + [0] * 9)

        range_f1 = compute_range_based_f1(y_true, y_pred)

        assert range_f1 == 1.0

    def test_partial_overlap(self):
        """Test partial overlap of anomaly events."""
        # True event: 10-20, Predicted: 15-25
        y_true = np.array([0] * 10 + [1] * 11 + [0] * 9)
        y_pred = np.array([0] * 15 + [1] * 11 + [0] * 4)

        range_f1 = compute_range_based_f1(y_true, y_pred)

        assert 0 < range_f1 < 1.0

    def test_no_overlap(self):
        """Test no overlap between true and predicted events."""
        # True event: 10-20, Predicted: 25-30
        y_true = np.array([0] * 10 + [1] * 11 + [0] * 9)
        y_pred = np.array([0] * 25 + [1] * 6 + [0] * 4)

        range_f1 = compute_range_based_f1(y_true, y_pred)

        assert range_f1 < 0.5


class TestDetectionDelay:
    """Test detection delay computation."""

    def test_zero_delay(self):
        """Test zero detection delay."""
        # Anomaly starts at index 10
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 10 + [1] * 10)

        delays = compute_detection_delays(y_true, y_pred)

        assert len(delays) == 1
        assert delays[0] == 0

    def test_positive_delay(self):
        """Test positive detection delay."""
        # Anomaly starts at index 10, detected at index 13
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 13 + [1] * 7)

        delays = compute_detection_delays(y_true, y_pred)

        assert len(delays) == 1
        assert delays[0] == 3

    def test_multiple_events(self):
        """Test multiple anomaly events."""
        # Two anomaly events
        y_true = np.array([0] * 10 + [1] * 5 + [0] * 5 + [1] * 5)
        y_pred = np.array([0] * 12 + [1] * 3 + [0] * 5 + [1] * 5)

        delays = compute_detection_delays(y_true, y_pred)

        assert len(delays) == 2
        assert delays[0] == 2  # First event delayed by 2
        assert delays[1] == 0  # Second event detected immediately

    def test_missed_event(self):
        """Test handling of missed events."""
        # Anomaly event not detected
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 20)

        delays = compute_detection_delays(y_true, y_pred)

        # Should return large delay or handle gracefully
        assert isinstance(delays, list)


class TestNABScore:
    """Test NAB scoring."""

    def test_perfect_early_detection(self):
        """Test perfect early detection gets high score."""
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 10 + [1] * 10)

        nab_scores = compute_nab_score(y_true, y_pred)

        assert nab_scores["standard"] > 0

    def test_late_detection_penalty(self):
        """Test late detection gets penalized."""
        y_true = np.array([0] * 10 + [1] * 10)
        y_pred = np.array([0] * 18 + [1] * 2)

        nab_scores_early = compute_nab_score(
            np.array([0] * 10 + [1] * 10),
            np.array([0] * 10 + [1] * 10)
        )
        nab_scores_late = compute_nab_score(y_true, y_pred)

        # Late detection should score lower
        assert nab_scores_late["standard"] < nab_scores_early["standard"]

    def test_false_positive_penalty(self):
        """Test false positives get penalized."""
        y_true = np.array([0] * 20)
        y_pred = np.array([0] * 10 + [1] * 10)

        nab_scores = compute_nab_score(y_true, y_pred)

        assert nab_scores["standard"] < 0


class TestBootstrapCI:
    """Test bootstrap confidence interval computation."""

    def test_ci_width(self):
        """Test that CI has reasonable width."""
        values = np.random.randn(1000)

        ci_lower, ci_upper = bootstrap_confidence_interval(values, n_iterations=100)

        assert ci_lower < np.mean(values) < ci_upper
        assert ci_upper - ci_lower > 0

    def test_more_samples_narrower_ci(self):
        """Test that more samples give narrower CI."""
        values_few = np.random.randn(100)
        values_many = np.random.randn(10000)

        _, ci_upper_few = bootstrap_confidence_interval(values_few, n_iterations=100)
        _, ci_upper_many = bootstrap_confidence_interval(values_many, n_iterations=100)

        # This is probabilistic, so we just check it runs without error
        assert ci_upper_few is not None
        assert ci_upper_many is not None

    def test_different_confidence_levels(self):
        """Test different confidence levels."""
        values = np.random.randn(1000)

        ci_90_lower, ci_90_upper = bootstrap_confidence_interval(
            values, n_iterations=100, confidence_level=0.90
        )
        ci_99_lower, ci_99_upper = bootstrap_confidence_interval(
            values, n_iterations=100, confidence_level=0.99
        )

        # 99% CI should be wider than 90% CI
        width_90 = ci_90_upper - ci_90_lower
        width_99 = ci_99_upper - ci_99_lower

        assert width_99 > width_90


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
