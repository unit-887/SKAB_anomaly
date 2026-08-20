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

    def compute_components(
        self,
        expert_nll: torch.Tensor,
        router_probs: torch.Tensor,
        uncertainty: torch.Tensor,
        mahalanobis_dist: torch.Tensor,
        transition_surprise: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute all 6 score components.
        
        Args:
            expert_nll: NLL from all experts (B, K)
            router_probs: Router probabilities (B, K)
            uncertainty: Epistemic uncertainty (B, 1)
            mahalanobis_dist: Mahalanobis distance (B, 1)
            transition_surprise: Temporal change (B, 1)
            
        Returns:
            Dictionary with component names and values
        """
        # Component 1: Normal expert NLL (expert 0)
        normal_nll = expert_nll[:, 0]  # (B,)
        
        # Component 2: Fault evidence (NLL difference)
        min_fault_nll = torch.min(expert_nll[:, 1:], dim=1).values  # (B,)
        fault_evidence = torch.clamp(normal_nll - min_fault_nll, min=0.0)
        
        # Component 3: Router fault probability (1 - prob of normal expert)
        router_fault_prob = 1.0 - router_probs[:, 0]  # (B,)
        
        # Component 4: Uncertainty (already computed)
        unc = uncertainty.squeeze(-1) if uncertainty.dim() == 2 else uncertainty
        
        # Component 5: Mahalanobis distance
        mahal = mahalanobis_dist.squeeze(-1) if mahalanobis_dist.dim() == 2 else mahalanobis_dist
        
        # Component 6: Transition surprise
        trans = transition_surprise.squeeze(-1) if transition_surprise.dim() == 2 else transition_surprise
        
        return {
            "normal_expert_nll": normal_nll,
            "fault_evidence": fault_evidence,
            "router_fault_prob": router_fault_prob,
            "uncertainty": unc,
            "mahalanobis": mahal,
            "transition_surprise": trans,
        }
    
    def compute_score(
        self,
        expert_nll: torch.Tensor,
        router_probs: torch.Tensor,
        uncertainty: torch.Tensor,
        mahalanobis_dist: torch.Tensor,
        transition_surprise: torch.Tensor,
        weights: Optional[Dict[str, float]] = None,
    ) -> torch.Tensor:
        """Compute combined anomaly score.
        
        Args:
            expert_nll: NLL from all experts (B, K)
            router_probs: Router probabilities (B, K)
            uncertainty: Epistemic uncertainty (B, 1)
            mahalanobis_dist: Mahalanobis distance (B, 1)
            transition_surprise: Temporal change (B, 1)
            weights: Optional weight overrides
            
        Returns:
            Combined anomaly score (B,)
        """
        components = self.compute_components(
            expert_nll=expert_nll,
            router_probs=router_probs,
            uncertainty=uncertainty,
            mahalanobis_dist=mahalanobis_dist,
            transition_surprise=transition_surprise,
        )
        
        # Use provided weights or learned weights
        beta1 = weights.get("beta1", self.weights["beta1"].item()) if weights else self.weights["beta1"].item()
        beta2 = weights.get("beta2", self.weights["beta2"].item()) if weights else self.weights["beta2"].item()
        beta3 = weights.get("beta3", self.weights["beta3"].item()) if weights else self.weights["beta3"].item()
        beta4 = weights.get("beta4", self.weights["beta4"].item()) if weights else self.weights["beta4"].item()
        beta5 = weights.get("beta5", self.weights["beta5"].item()) if weights else self.weights["beta5"].item()
        beta6 = weights.get("beta6", self.weights["beta6"].item()) if weights else self.weights["beta6"].item()
        
        score = (
            beta1 * components["normal_expert_nll"] +
            beta2 * components["fault_evidence"] +
            beta3 * components["router_fault_prob"] +
            beta4 * components["uncertainty"] +
            beta5 * components["mahalanobis"] +
            beta6 * components["transition_surprise"]
        )
        
        return score
    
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
    
    def update_ewma_threshold(self, score: torch.Tensor) -> torch.Tensor:
        """Update EWMA and return dynamic threshold.
        
        Args:
            score: Current anomaly score
            
        Returns:
            Dynamic threshold value
        """
        self.update_ewma(score.mean().item())
        return torch.tensor(self.compute_dynamic_threshold())
    
    def apply_hysteresis_filter(self, score: torch.Tensor, threshold: float) -> bool:
        """Apply hysteresis filtering for a single score.
        
        Args:
            score: Current anomaly score
            threshold: Decision threshold
            
        Returns:
            Alarm decision (True/False)
        """
        above = score >= threshold
        
        # Track consecutive above/below
        if not hasattr(self, 'consecutive_above'):
            self.consecutive_above = 0
            self.consecutive_below = 0
            self.alarm_active = False
        
        if above:
            self.consecutive_above += 1
            self.consecutive_below = 0
            if self.consecutive_above >= self.hysteresis_m:
                self.alarm_active = True
        else:
            self.consecutive_below += 1
            self.consecutive_above = 0
            if self.consecutive_below >= self.hysteresis_n:
                self.alarm_active = False
        
        return self.alarm_active
    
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
