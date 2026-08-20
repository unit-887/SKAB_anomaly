"""JEPA Predictor with EMA Target Encoder and collapse prevention."""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class JEPAPredictor(nn.Module):
    """JEPA Predictor: Predicts target latents from context latents."""
    
    def __init__(self, context_length=12, target_length=4, latent_dim=64, hidden_dim=256):
        super().__init__()
        self.context_length = context_length
        self.target_length = target_length
        self.latent_dim = latent_dim
        flatten_dim = context_length * latent_dim
        
        self.predictor = nn.Sequential(
            nn.Linear(flatten_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, target_length * latent_dim),
        )
    
    def forward(self, z_c):
        B = z_c.shape[0]
        return self.predictor(z_c.view(B, -1)).view(B, self.target_length, self.latent_dim)


class EMATargetEncoder(nn.Module):
    """EMA Target Encoder for JEPA.
    
    Maintains an exponential moving average of the predictor encoder weights.
    Used to generate stable target representations for training.
    
    Args:
        encoder: Source encoder to copy weights from
        decay: EMA decay factor (default: 0.999)
    """
    
    def __init__(self, encoder: nn.Module, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.target_encoder = None
        
        # Initialize target encoder immediately
        sd = {k: v.clone().detach() for k, v in encoder.state_dict().items()}
        try:
            self.target_encoder = encoder.__class__(
                num_channels=getattr(encoder, "num_channels", 8),
                latent_dim=getattr(encoder, "latent_dim", 64),
                latent_length=getattr(encoder, "latent_length", 16),
                hidden_dim=getattr(encoder, "hidden_dim", 64),
                num_layers=4,
            )
            self.target_encoder.load_state_dict(sd)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
        except Exception as e:
            logger.warning(f"Failed to initialize target encoder: {e}")
            self.target_encoder = None

    @torch.no_grad()
    def update(self, source: nn.Module):
        """Update target encoder weights using EMA."""
        if self.target_encoder is None:
            return
        src = dict(source.named_parameters())
        tgt = dict(self.target_encoder.named_parameters())
        for n, tp in tgt.items():
            if n in src:
                tp.mul_(self.decay).add_(src[n], alpha=1.0-self.decay)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input with stop-gradient."""
        if self.target_encoder is None:
            raise RuntimeError("Target encoder not initialized")
        return self.target_encoder(x)
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward() - encode input with stop-gradient."""
        with torch.no_grad():
            return self.forward(x)


def compute_jepa_loss(z_pred, z_target, lambda_var=1.0, lambda_cov=0.01):
    """Compute JEPA loss with variance and covariance regularization (VICReg-style).
    
    Args:
        z_pred: Predicted latents, shape (B, L_t, d)
        z_target: Target latents, shape (B, L_t, d)
        lambda_var: Weight for variance regularization
        lambda_cov: Weight for covariance regularization
    
    Returns:
        total_loss, pred_loss, var_loss, cov_loss
    """
    # Flatten to (B * L_t, d) for proper covariance computation
    B, L_t, d = z_pred.shape
    z_pred_flat = z_pred.reshape(-1, d)  # (N, d) where N = B * L_t
    z_target_flat = z_target.reshape(-1, d)
    
    # Prediction loss (MSE)
    pred_loss = F.mse_loss(z_pred_flat, z_target_flat)
    
    # Variance regularization (VICReg style)
    var_z = z_pred_flat.var(dim=0)  # (d,)
    var_loss = torch.relu(1.0 - torch.sqrt(var_z + 1e-8)).mean()
    
    # Covariance regularization
    z_centered = z_pred_flat - z_pred_flat.mean(dim=0, keepdim=True)  # (N, d)
    N = z_pred_flat.shape[0]
    cov = (z_centered.T @ z_centered) / (N - 1)  # (d, d)
    mask = 1.0 - torch.eye(d, device=cov.device)
    cov_off = cov * mask
    cov_loss = (cov_off ** 2).sum() / d
    
    total_loss = pred_loss + lambda_var * var_loss + lambda_cov * cov_loss
    return total_loss, pred_loss, var_loss, cov_loss
