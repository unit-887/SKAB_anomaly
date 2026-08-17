"""Calibrated Anomaly Scorer.

Combines 6 score components into a final anomaly score with
learnable weights and EWMA-based dynamic thresholding.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CalibratedAnomalyScorer(nn.Module):
    """Multi-component anomaly scorer with calibration.

    Combines 6 score components:
    1. Normal expert NLL
    2. Fault evidence (NLL difference)
    3. Router fault probability
    4. Epistemic uncertainty
    5. Mahalanobis distance in latent space
    6. Transition surprise (temporal change)

    Attributes:
        num_experts: Number of expert networks.
        latent_dim: Dimension of latent representations.
        weights: Learnable/calibrated weights for each component.
        threshold: Decision threshold.
    """

    def __init__(
        self,
        num_experts: int = 6,
        latent_dim: int = 64,
    ) -> None:
        """Initialize anomaly scorer.

        Args:
            num_experts: Number of experts in MoS.
            latent_dim: Latent dimension from encoder.
        """
        super().__init__()

        self.num_experts = num_experts
        self.latent_dim = latent_dim

        # Score weights (initialized to 1.0, calibrated in Phase 4)
        self.weights = nn.ParameterDict({
            "beta1": nn.Parameter(torch.tensor(1.0)),  # normal_nll
            "beta2": nn.Parameter(torch.tensor(1.0)),  # fault_evidence
            "beta3": nn.Parameter(torch.tensor(1.0)),  # router_fault_prob
            "beta4": nn.Parameter(torch.tensor(0.5)),  # uncertainty
            "beta5": nn.Parameter(torch.tensor(0.1)),  # mahalanobis
            "beta6": nn.Parameter(torch.tensor(0.5)),  # transition_surprise
        })

        # Decision threshold (calibrated in Phase 4)
        self.register_buffer("threshold", torch.tensor(0.5))

        # EWMA state for dynamic thresholding
        self.register_buffer("ewma_mean", torch.tensor(0.0))
        self.register_buffer("ewma_var", torch.tensor(1.0))
        self.ewma_alpha = 0.99  # Smoothing factor

        # Hysteresis parameters
        self.hysteresis_m = 3  # Consecutive points to trigger alarm
        self.hysteresis_n = 5  # Consecutive points to clear alarm

    def set_weights(self, weights_dict: Dict[str, float]) -> None:
        """Set calibrated weights.

        Args:
            weights_dict: Dictionary with beta1...beta6 values.
        """
        for key, value in weights_dict.items():
            if key in self.weights:
                self.weights[key].data.fill_(value)

        logger.info(f"Set scorer weights: {weights_dict}")

    def set_threshold(self, threshold: float) -> None:
        """Set decision threshold.

        Args:
            threshold: Threshold value.
        """
        self.threshold.data.fill_(threshold)
        logger.info(f"Set threshold: {threshold:.4f}")

    def set_normal_stats(
        self,
        mean: float,
        std: float,
    ) -> None:
        """Set normal distribution statistics for EWMA.

        Args:
            mean: Mean of normal scores.
            std: Standard deviation of normal scores.
        """
        self.ewma_mean.data.fill_(mean)
        self.ewma_var.data.fill_(std ** 2)

    def update_ewma(self, score: float) -> None:
        """Update EWMA statistics with new score.

        Args:
            score: Current anomaly score.
        """
        alpha = self.ewma_alpha
        self.ewma_mean.data = alpha * self.ewma_mean + (1 - alpha) * score
        diff = score - self.ewma_mean.item()
        self.ewma_var.data = alpha * self.ewma_var + (1 - alpha) * (diff ** 2)

    def compute_dynamic_threshold(
        self,
        z_score: float = 3.0,
    ) -> float:
        """Compute dynamic threshold based on EWMA statistics.

        Args:
            z_score: Number of standard deviations above mean.

        Returns:
            Dynamic threshold value.
        """
        std = torch.sqrt(torch.clamp(self.ewma_var, min=1e-8))
        dynamic_thresh = self.ewma_mean + z_score * std
        return max(dynamic_thresh.item(), self.threshold.item())

    def forward(
        self,
        normal_nll: torch.Tensor,
        fault_evidence: torch.Tensor,
        router_fault_prob: torch.Tensor,
        uncertainty: torch.Tensor,
        mahalanobis: torch.Tensor,
        transition_surprise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute combined anomaly score.

        Args:
            normal_nll: NLL from normal expert (B,).
            fault_evidence: Evidence for fault (B,).
            router_fault_prob: Router's fault probability (B,).
            uncertainty: Epistemic uncertainty (B,).
            mahalanobis: Mahalanobis distance (B,).
            transition_surprise: Temporal change (B,).

        Returns:
            Combined anomaly score (B,).
        """
        if transition_surprise is None:
            transition_surprise = torch.zeros_like(normal_nll)

        # Combine components with learned weights
        score = (
            self.weights["beta1"] * normal_nll +
            self.weights["beta2"] * fault_evidence +
            self.weights["beta3"] * router_fault_prob +
            self.weights["beta4"] * uncertainty +
            self.weights["beta5"] * mahalanobis +
            self.weights["beta6"] * transition_surprise
        )

        return score

    def predict(
        self,
        score: torch.Tensor,
        use_hysteresis: bool = True,
    ) -> torch.Tensor:
        """Predict anomaly labels from scores.

        Args:
            score: Anomaly scores (B,).
            use_hysteresis: Whether to apply hysteresis filtering.

        Returns:
            Binary predictions (B,).
        """
        predictions = (score >= self.threshold).float()

        # Note: Hysteresis requires temporal context, applied at inference time
        return predictions

    @torch.no_grad()
    def apply_hysteresis(
        self,
        predictions: np.ndarray,
    ) -> np.ndarray:
        """Apply hysteresis filtering to prediction sequence.

        Requires m consecutive positives to trigger alarm,
        n consecutive negatives to clear.

        Args:
            predictions: Binary prediction sequence (T,).

        Returns:
            Filtered predictions (T,).
        """
        m = self.hysteresis_m
        n = self.hysteresis_n

        filtered = np.zeros_like(predictions)
        in_alarm = False
        positive_count = 0
        negative_count = 0

        for i, pred in enumerate(predictions):
            if not in_alarm:
                if pred == 1:
                    positive_count += 1
                    if positive_count >= m:
                        in_alarm = True
                        filtered[i] = 1
                else:
                    positive_count = 0
            else:
                if pred == 0:
                    negative_count += 1
                    if negative_count >= n:
                        in_alarm = False
                        filtered[i] = 0
                else:
                    negative_count = 0
                    filtered[i] = 1

        return filtered

    def get_explanation(
        self,
        normal_nll: torch.Tensor,
        fault_evidence: torch.Tensor,
        router_fault_prob: torch.Tensor,
        uncertainty: torch.Tensor,
        mahalanobis: torch.Tensor,
        transition_surprise: torch.Tensor,
    ) -> Dict[str, Any]:
        """Get explanation for anomaly score.

        Args:
            All score components as tensors.

        Returns:
            Dictionary with contribution breakdown.
        """
        contributions = {
            "normal_nll": float(self.weights["beta1"] * normal_nll),
            "fault_evidence": float(self.weights["beta2"] * fault_evidence),
            "router_fault_prob": float(self.weights["beta3"] * router_fault_prob),
            "uncertainty": float(self.weights["beta4"] * uncertainty),
            "mahalanobis": float(self.weights["beta5"] * mahalanobis),
            "transition_surprise": float(self.weights["beta6"] * transition_surprise),
        }

        total = sum(abs(v) for v in contributions.values()) + 1e-8

        # Normalize to percentages
        percentages = {k: abs(v) / total * 100 for k, v in contributions.items()}

        # Find dominant factor
        dominant = max(percentages, key=percentages.get)

        return {
            "contributions": contributions,
            "percentages": percentages,
            "dominant_factor": dominant,
            "total_score": float(sum(contributions.values())),
        }
