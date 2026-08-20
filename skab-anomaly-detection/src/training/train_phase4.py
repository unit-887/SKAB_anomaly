"""Phase 4: Threshold Calibration and Anomaly Scorer Training.

Calibrates the 6-term anomaly scorer weights and decision threshold
using validation set only. Computes normal latent statistics for
Mahalanobis distance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from scipy.optimize import minimize
from sklearn.metrics import f1_score, precision_recall_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.windowing import SlidingWindowGenerator
from src.models.encoder import CHARMJPAEncoder
from src.models.experts import MixtureOfSpecialists
from src.models.router import HierarchicalMemoryRouter
from src.models.anomaly_score import CalibratedAnomalyScorer
from src.evaluation.metrics import evaluate_comprehensive

logger = logging.getLogger(__name__)


class Phase4Calibrator:
    """Calibrator for Phase 4: Anomaly Score Threshold."""

    def __init__(
        self,
        encoder: CHARMJPAEncoder,
        experts: MixtureOfSpecialists,
        router: Optional[HierarchicalMemoryRouter],
        config: Dict[str, Any],
        device: torch.device,
    ) -> None:
        """Initialize calibrator."""
        self.encoder = encoder.to(device)
        self.encoder.eval()

        self.experts = experts.to(device)
        self.experts.eval()

        self.router = router
        if self.router is not None:
            self.router = self.router.to(device)
            self.router.eval()

        self.config = config
        self.device = device

        # Initialize scorer
        self.scorer = CalibratedAnomalyScorer(
            num_experts=config.get("num_experts", 6),
            latent_dim=config.get("latent_dim", 64),
        ).to(device)
        self.scorer.eval()

    @torch.no_grad()
    def compute_score_components(
        self, dataloader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Compute all 6 anomaly score components on dataset.

        Returns:
            Tuple of (labels, scores, components_dict).
        """
        all_labels = []
        all_scores = []
        components: Dict[str, List[float]] = {
            "normal_nll": [],
            "fault_evidence": [],
            "router_fault_prob": [],
            "uncertainty": [],
            "mahalanobis": [],
            "transition_surprise": [],
        }

        prev_router_probs = None

        pbar = tqdm(dataloader, desc="Computing score components")

        for batch in pbar:
            windows = batch["window"].to(self.device)
            labels = batch["label_point"].cpu().numpy()
            fault_types = batch["fault_type_id"].to(self.device)

            B = windows.shape[0]

            # Encode
            Z = self.encoder(windows)  # B x L x d
            Z_c = Z[:, :12, :]  # B x 12 x d
            Z_t = Z[:, 12:, :]  # B x 4 x d

            # Expert NLLs
            nlls = []
            for k in range(self.experts.num_experts):
                mu_k, logvar_k = self.experts.experts[k](Z_c)
                nll_k = self._compute_nll(mu_k, logvar_k, Z_t)
                nlls.append(nll_k.cpu().numpy())

            nlls = np.stack(nlls, axis=1)  # B x K

            # Normal expert NLL (expert 0)
            normal_nll = nlls[:, 0]

            # Fault evidence: max(0, normal_nll - min(fault_nlls))
            fault_nlls = nlls[:, 1:]
            min_fault_nll = fault_nlls.min(axis=1)
            fault_evidence = np.maximum(0, normal_nll - min_fault_nll)

            # Router outputs
            router_fault_prob = np.zeros(B)
            uncertainty = np.ones(B) * 0.5
            transition_surprise = np.zeros(B)

            if self.router is not None:
                macro_logits, expert_logits, unc = self.router(Z)
                expert_probs = torch.softmax(expert_logits, dim=-1)

                # Fault probability = 1 - prob(normal expert)
                router_fault_prob = (1 - expert_probs[:, 0]).cpu().numpy()
                uncertainty = unc.squeeze(-1).cpu().numpy()

                # Transition surprise
                if prev_router_probs is not None:
                    # Compute L1 change from previous batch
                    # Note: This is approximate across batches
                    transition_surprise = np.abs(router_fault_prob - prev_router_probs[:B]).clip(0, 1)

                prev_router_probs = expert_probs[:, 0].cpu().numpy()

            # Mahalanobis distance (computed later with full stats)
            # For now, use simplified version
            Z_flat = Z.view(B, -1)  # B x (L*d)
            mahalanobis = torch.norm(Z_flat, dim=-1).cpu().numpy()

            # Accumulate
            all_labels.extend(labels)
            components["normal_nll"].extend(normal_nll.tolist())
            components["fault_evidence"].extend(fault_evidence.tolist())
            components["router_fault_prob"].extend(router_fault_prob.tolist())
            components["uncertainty"].extend(uncertainty.tolist())
            components["mahalanobis"].extend(mahalanobis.tolist())
            components["transition_surprise"].extend(transition_surprise.tolist())

        # Convert to arrays
        all_labels = np.array(all_labels)
        for k in components:
            components[k] = np.array(components[k])

        # Compute combined score with default weights
        # Will be optimized below
        default_weights = {
            "beta1": 1.0,  # normal_nll
            "beta2": 1.0,  # fault_evidence
            "beta3": 1.0,  # router_fault_prob
            "beta4": 0.5,  # uncertainty
            "beta5": 0.1,  # mahalanobis
            "beta6": 0.5,  # transition_surprise
        }

        all_scores = (
            default_weights["beta1"] * components["normal_nll"] +
            default_weights["beta2"] * components["fault_evidence"] +
            default_weights["beta3"] * components["router_fault_prob"] +
            default_weights["beta4"] * components["uncertainty"] +
            default_weights["beta5"] * components["mahalanobis"] +
            default_weights["beta6"] * components["transition_surprise"]
        )

        # Normalize scores to [0, 1]
        score_min, score_max = all_scores.min(), all_scores.max()
        if score_max > score_min:
            all_scores = (all_scores - score_min) / (score_max - score_min)

        return all_labels, all_scores, components

    def _compute_nll(
        self, mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute Gaussian NLL per sample."""
        B = mu.shape[0]
        var = torch.clamp(torch.exp(logvar), min=1e-6)

        # NLL = 0.5 * sum(log σ² + (x - μ)² / σ²)
        diff = (target - mu) ** 2
        nll = 0.5 * (logvar + diff / var)

        # Sum over latent dims, average over batch
        nll = nll.view(B, -1).sum(dim=1)

        return nll

    def _objective(
        self,
        weights: np.ndarray,
        components: Dict[str, np.ndarray],
        labels: np.ndarray,
    ) -> float:
        """Objective function for weight optimization (maximize F1)."""
        beta1, beta2, beta3, beta4, beta5, beta6 = weights

        # Ensure positive weights
        weights = np.abs(weights)

        scores = (
            weights[0] * components["normal_nll"] +
            weights[1] * components["fault_evidence"] +
            weights[2] * components["router_fault_prob"] +
            weights[3] * components["uncertainty"] +
            weights[4] * components["mahalanobis"] +
            weights[5] * components["transition_surprise"]
        )

        # Normalize
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores = (scores - s_min) / (s_max - s_min)

        # Find optimal threshold for these weights
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_f1 = f1_scores[best_idx]

        # Negative because we minimize
        return -best_f1

    def calibrate(
        self,
        val_loader: DataLoader,
    ) -> Tuple[Dict[str, float], float]:
        """Calibrate scorer weights and threshold.

        Returns:
            Tuple of (optimal_weights, optimal_threshold).
        """
        logger.info("Computing score components on validation set...")

        labels, _, components = self.compute_score_components(val_loader)

        logger.info(f"Validation samples: {len(labels)}")
        logger.info(f"Anomaly ratio: {labels.mean():.4f}")

        # Initial weights
        initial_weights = np.array([1.0, 1.0, 1.0, 0.5, 0.1, 0.5])

        # Optimize weights
        logger.info("Optimizing score weights...")
        result = minimize(
            self._objective,
            initial_weights,
            args=(components, labels),
            method="Nelder-Mead",
            options={"maxiter": 100},
        )

        optimal_weights = np.abs(result.x)
        logger.info(f"Optimal weights: {optimal_weights}")

        # Compute final scores with optimal weights
        scores = (
            optimal_weights[0] * components["normal_nll"] +
            optimal_weights[1] * components["fault_evidence"] +
            optimal_weights[2] * components["router_fault_prob"] +
            optimal_weights[3] * components["uncertainty"] +
            optimal_weights[4] * components["mahalanobis"] +
            optimal_weights[5] * components["transition_surprise"]
        )

        # Normalize
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores = (scores - s_min) / (s_max - s_min)

        # Find optimal threshold
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

        logger.info(f"Optimal threshold: {optimal_threshold:.4f}")
        logger.info(f"Best validation F1: {-result.fun:.4f}")

        # Store calibration results
        calibration_results = {
            "weights": {
                "beta1": float(optimal_weights[0]),
                "beta2": float(optimal_weights[1]),
                "beta3": float(optimal_weights[2]),
                "beta4": float(optimal_weights[3]),
                "beta5": float(optimal_weights[4]),
                "beta6": float(optimal_weights[5]),
            },
            "threshold": float(optimal_threshold),
            "val_f1": float(-result.fun),
        }

        # Update scorer with calibrated weights
        self.scorer.set_weights(calibration_results["weights"])
        self.scorer.set_threshold(optimal_threshold)

        return calibration_results["weights"], optimal_threshold


def run_phase4(
    config_path: Path,
    encoder: CHARMJPAEncoder,
    experts: MixtureOfSpecialists,
    router: Optional[HierarchicalMemoryRouter],
    val_dataset: SlidingWindowGenerator,
    output_dir: Path,
    device: torch.device,
) -> Tuple[CalibratedAnomalyScorer, Dict[str, Any]]:
    """Run Phase 4 calibration."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    phase4_config = config.get("phase4", {})

    logger.info("Starting Phase 4: Threshold Calibration")

    # Create calibrator
    calibrator = Phase4Calibrator(
        encoder=encoder,
        experts=experts,
        router=router,
        config=phase4_config,
        device=device,
    )

    # Data loader
    batch_size = phase4_config.get("batch_size", 64)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # Calibrate
    weights, threshold = calibrator.calibrate(val_loader)

    calibration_results = {
        "weights": weights,
        "threshold": threshold,
    }

    logger.info("Phase 4 calibration completed")

    return calibrator.scorer, calibration_results
