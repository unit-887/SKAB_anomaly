"""
Minimal test suite for HMA-JEPA-MoS model components.

Tests verify that core model classes can be instantiated and perform forward passes.
These are smoke tests to ensure the implementation is runnable.
"""

import pytest
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.encoder import CHARMJPAEncoder
from models.jepa import JEPAPredictor, EMATargetEncoder, compute_jepa_loss
from models.experts import MixtureOfSpecialists, ExpertConfig
from models.router import HierarchicalMemoryRouter, RouterConfig
from models.anomaly_score import CalibratedAnomalyScorer
from training.losses import FocalLoss, gaussian_nll_loss


class TestModelForwardPass:
    """Smoke tests for model forward passes."""

    def test_encoder_forward(self):
        """Test encoder can process input and produce output."""
        encoder = CHARMJPAEncoder(
            num_channels=8,
            latent_dim=64,
            latent_length=16,
            hidden_dim=64,
            num_layers=4,
        )
        
        x = torch.randn(4, 64, 8)  # B, T, F
        z = encoder(x)
        
        assert z.shape == (4, 16, 64), f"Expected (4, 16, 64), got {z.shape}"
        assert not torch.isnan(z).any()

    def test_predictor_forward(self):
        """Test JEPA predictor forward pass."""
        predictor = JEPAPredictor(
            context_length=12,
            target_length=4,
            latent_dim=64,
            hidden_dim=128,
        )
        
        z_c = torch.randn(4, 12, 64)
        z_pred = predictor(z_c)
        
        assert z_pred.shape == (4, 4, 64)
        assert not torch.isnan(z_pred).any()

    def test_experts_forward(self):
        """Test Mixture of Experts forward pass."""
        config = ExpertConfig(
            input_dim=64,
            context_length=12,
            target_length=4,
            hidden_dim=128,
            lstm_layers=2,
            dropout=0.2,
            num_experts=6,
        )
        mos = MixtureOfSpecialists(config)
        
        z_c = torch.randn(4, 12, 64)
        mu, logvar = mos(z_c)
        
        assert mu.shape[0] == 4
        assert mu.shape[1] == 6  # num_experts
        assert not torch.isnan(mu).any()
        assert not torch.isnan(logvar).any()

    def test_router_forward(self):
        """Test Hierarchical Memory Router forward pass."""
        config = RouterConfig(
            input_dim=64,
            latent_length=16,
            hidden_dim=128,
            num_macro_classes=4,
            num_experts=6,
        )
        router = HierarchicalMemoryRouter(config)
        
        z = torch.randn(4, 16, 64)
        output = router(z)
        macro_logits = output['macro_logits']
        expert_logits = output['expert_logits']
        uncertainty = output['uncertainty']
        
        assert macro_logits.shape == (4, 4)
        assert expert_logits.shape == (4, 6)
        assert uncertainty.shape == (4, 1)
        assert not torch.isnan(macro_logits).any()
        assert not torch.isnan(expert_logits).any()
        assert not torch.isnan(uncertainty).any()

    def test_scorer_forward(self):
        """Test Calibrated Anomaly Scorer forward pass."""
        scorer = CalibratedAnomalyScorer(
            num_experts=6,
            latent_dim=64,
        )
        
        batch_size = 4
        
        # Compute all 6 score components as expected by the scorer
        normal_nll = torch.randn(batch_size)  # NLL from expert 0 (normal)
        fault_evidence = torch.rand(batch_size) * 5.0  # Difference between normal and min fault NLL
        router_fault_prob = torch.rand(batch_size)  # 1 - pi_0
        uncertainty = torch.rand(batch_size, 1)  # Evidential uncertainty
        mahalanobis = torch.rand(batch_size, 1) * 10  # Mahalanobis distance
        transition_surprise = torch.rand(batch_size, 1)  # Router probability change
        
        score = scorer(
            normal_nll=normal_nll,
            fault_evidence=fault_evidence,
            router_fault_prob=router_fault_prob,
            uncertainty=uncertainty,
            mahalanobis=mahalanobis,
            transition_surprise=transition_surprise,
        )
        
        assert score.shape == (batch_size,)
        assert not torch.isnan(score).any()


class TestLossFunctions:
    """Tests for loss functions."""

    def test_jepa_loss(self):
        """Test JEPA loss computation."""
        z_pred = torch.randn(4, 4, 64)
        z_target = torch.randn(4, 4, 64)
        
        total_loss, pred_loss, var_loss, cov_loss = compute_jepa_loss(z_pred, z_target)
        
        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.ndim == 0
        assert not torch.isnan(total_loss)

    def test_focal_loss(self):
        """Test Focal Loss."""
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
        
        logits = torch.randn(4, 6)
        targets = torch.randint(0, 6, (4,))
        
        loss = loss_fn(logits, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0

    def test_gaussian_nll_loss(self):
        """Test Gaussian NLL loss."""
        mu = torch.randn(4, 4, 64)
        logvar = torch.randn(4, 4, 64)
        target = torch.randn(4, 4, 64)
        
        loss = gaussian_nll_loss(mu, logvar, target)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert not torch.isnan(loss)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
