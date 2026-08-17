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
    """EMA Target Encoder for JEPA."""
    
    def __init__(self, encoder, decay=0.999):
        super().__init__()
        self.decay = decay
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
        except Exception:
            self.target_encoder = None

    @torch.no_grad()
    def update(self, source):
        if self.target_encoder is None:
            return
        src = dict(source.named_parameters())
        tgt = dict(self.target_encoder.named_parameters())
        for n, tp in tgt.items():
            if n in src:
                tp.mul_(self.decay).add_(src[n], alpha=1.0-self.decay)

    def forward(self, x):
        if self.target_encoder is None:
            raise RuntimeError("Target encoder not initialized")
        return self.target_encoder(x)


def compute_jepa_loss(z_pred, z_target, lambda_var=1.0, lambda_cov=0.01):
    """Compute JEPA loss with variance and covariance regularization (VICReg-style)."""
    pred_loss = F.mse_loss(z_pred, z_target)
    var_z = z_pred.var(dim=0).mean()
    var_loss = torch.relu(1.0 - torch.sqrt(var_z + 1e-8))
    z_centered = z_pred - z_pred.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / (z_pred.shape[0] - 1)
    cov_off = cov * (~torch.eye(cov.shape[0], device=cov.device).bool()).float()
    cov_loss = (cov_off ** 2).sum() / cov.shape[0]
    total_loss = pred_loss + lambda_var * var_loss + lambda_cov * cov_loss
    return total_loss, pred_loss, var_loss, cov_loss
