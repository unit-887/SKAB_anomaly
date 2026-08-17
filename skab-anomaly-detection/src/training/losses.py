"""
Loss functions for HMA-JEPA-MoS training.

Implements all loss functions used across the 4 training phases:
  - Phase 1: JEPA predictive loss + VICReg/Barlow Twins
  - Phase 2: Gaussian NLL + Hard Example Mining
  - Phase 3: Cross-entropy + Focal Loss + Load Balancing
  - Phase 4: Calibration losses

Author: MLOps Team
Version: 1.0.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import numpy as np


class JEPALoss(nn.Module):
    """
    JEPA predictive pretraining loss with collapse prevention.
    
    Combines three terms:
      L_JEPA = L_pred + λ_v · L_var + λ_c · L_cov
    
    Where:
      L_pred: Prediction MSE between predicted and target latents
      L_var: Variance regularization (prevents collapse)
      L_cov: Covariance regularization (reduces redundancy)
    
    Alternatively supports Barlow Twins loss for collapse prevention.
    """
    
    def __init__(
        self,
        lambda_var: float = 1.0,
        lambda_cov: float = 0.01,
        gamma: float = 1.0,
        eps: float = 1e-4,
        use_barlow_twins: bool = False,
        barlow_lambda_off: float = 0.005
    ):
        super().__init__()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.gamma = gamma
        self.eps = eps
        self.use_barlow_twins = use_barlow_twins
        self.barlow_lambda_off = barlow_lambda_off
    
    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute JEPA loss.
        
        Args:
            z_pred: Predicted latents, shape (B, L_t, d)
            z_target: Target latents (from EMA encoder), shape (B, L_t, d)
            
        Returns:
            Dictionary with loss components:
                - total: Total JEPA loss
                - prediction: Prediction MSE loss
                - variance: Variance regularization loss
                - covariance: Covariance regularization loss
        """
        B, L_t, d = z_pred.shape
        
        # Flatten for computation: (B * L_t, d)
        z_pred_flat = z_pred.reshape(-1, d)
        z_target_flat = z_target.reshape(-1, d)
        
        # Stop-gradient on target
        z_target_sg = z_target_flat.detach()
        
        # Prediction loss (MSE)
        L_pred = F.mse_loss(z_pred_flat, z_target_sg)
        
        if self.use_barlow_twins:
            # Barlow Twins collapse prevention
            L_var, L_cov = self._barlow_twins_loss(z_pred_flat, z_target_sg)
        else:
            # VICReg-style collapse prevention
            L_var = self._variance_loss(z_pred_flat)
            L_cov = self._covariance_loss(z_pred_flat)
        
        # Total loss
        L_total = L_pred + self.lambda_var * L_var + self.lambda_cov * L_cov
        
        return {
            'total': L_total,
            'prediction': L_pred,
            'variance': L_var,
            'covariance': L_cov
        }
    
    def _variance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        VICReg variance regularization.
        
        Encourages each latent dimension to have sufficient variance:
          L_var = (1/d) Σⱼ max(0, γ - sqrt(Var(z_j) + ε))
        
        Args:
            z: Latents, shape (N, d) where N = B * L_t
            
        Returns:
            variance_loss: Scalar variance regularization loss
        """
        # Compute variance per dimension
        var = z.var(dim=0) + self.eps  # (d,)
        
        # Penalize low variance
        std = torch.sqrt(var)
        L_var = torch.clamp(self.gamma - std, min=0.0).mean()
        
        return L_var
    
    def _covariance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        VICReg covariance regularization.
        
        Reduces redundancy between latent dimensions:
          L_cov = (1/d) Σ_{i≠j} C²_{ij}
        
        Args:
            z: Latents, shape (N, d)
            
        Returns:
            covariance_loss: Scalar covariance regularization loss
        """
        # Center features
        z_centered = z - z.mean(dim=0, keepdim=True)
        
        # Compute covariance matrix (unnormalized)
        N, d = z.shape
        cov = torch.matmul(z_centered.T, z_centered) / (N - 1)  # (d, d)
        
        # Zero out diagonal
        mask = 1.0 - torch.eye(d, device=z.device)
        cov_off_diag = cov * mask
        
        # Sum of squared off-diagonal elements
        L_cov = (cov_off_diag ** 2).sum() / d
        
        return L_cov
    
    def _barlow_twins_loss(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Barlow Twins collapse prevention.
        
        Computes cross-correlation matrix between predictions and targets,
        then pushes diagonal to 1 and off-diagonal to 0.
        
        L_BT = Σᵢ(1 - C_ii)² + λ_off · Σ_{i≠j} C²_{ij}
        
        Args:
            z_pred: Predicted latents, shape (N, d)
            z_target: Target latents (stop-grad), shape (N, d)
            
        Returns:
            L_var: Diagonal loss (variance)
            L_cov: Off-diagonal loss (covariance)
        """
        # Normalize along batch dimension
        z_pred_norm = (z_pred - z_pred.mean(dim=0)) / (z_pred.std(dim=0) + self.eps)
        z_target_norm = (z_target - z_target.mean(dim=0)) / (z_target.std(dim=0) + self.eps)
        
        # Cross-correlation matrix
        N, d = z_pred.shape
        C = torch.matmul(z_pred_norm.T, z_target_norm) / N  # (d, d)
        
        # Diagonal loss (push to 1)
        diag = torch.diag(C)
        L_var = ((1.0 - diag) ** 2).sum()
        
        # Off-diagonal loss (push to 0)
        mask = 1.0 - torch.eye(d, device=z.device)
        C_off = C * mask
        L_cov = (C_off ** 2).sum()
        
        return L_var, L_cov


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)
    
    Down-weights easy examples and focuses training on hard ones.
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Focal Loss.
        
        Args:
            logits: Raw logits, shape (B, K) or (B,)
            targets: Class indices (long) or probabilities (float)
            
        Returns:
            focal_loss: Scalar or per-sample loss
        """
        if logits.dim() == 1:
            # Binary case
            probs = torch.sigmoid(logits)
            targets_float = targets.float()
            
            # Compute focal weight
            p_t = probs * targets_float + (1 - probs) * (1 - targets_float)
            focal_weight = (1.0 - p_t) ** self.gamma
            
            # Compute BCE
            bce = -(targets_float * torch.log(probs + 1e-8) + 
                   (1 - targets_float) * torch.log(1 - probs + 1e-8))
            
            loss = self.alpha * focal_weight * bce
            
        else:
            # Multi-class case
            probs = F.softmax(logits, dim=-1)
            
            if targets.dtype == torch.long:
                # Gather probabilities for target classes
                B = targets.shape[0]
                p_t = probs.gather(1, targets.unsqueeze(-1)).squeeze(-1)
            else:
                # Targets are already probabilities
                p_t = (probs * targets).sum(dim=-1)
            
            # Compute focal weight
            focal_weight = (1.0 - p_t) ** self.gamma
            
            # Compute cross-entropy
            ce = -torch.log(p_t + 1e-8)
            
            loss = self.alpha * focal_weight * ce
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class HardExampleMiningLoss(nn.Module):
    """
    Hard Example Mining (HEM) wrapper for any base loss.
    
    Selects top-k hardest examples based on loss magnitude
    and computes loss only on those examples.
    """
    
    def __init__(
        self,
        base_loss_fn: nn.Module,
        percentile: float = 0.25,
        warmup_epochs: int = 5,
        min_samples: int = 8
    ):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.percentile = percentile
        self.warmup_epochs = warmup_epochs
        self.min_samples = min_samples
        self.current_epoch = 0
    
    def step(self):
        """Increment epoch counter."""
        self.current_epoch += 1
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        skip_hem: bool = False
    ) -> torch.Tensor:
        """
        Compute loss with Hard Example Mining.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            skip_hem: If True, compute loss on all samples
            
        Returns:
            hem_loss: Loss computed on hard examples only
        """
        # Compute per-sample loss
        if isinstance(self.base_loss_fn, nn.GaussianNLLLoss):
            # Special handling for Gaussian NLL
            loss_per_sample = self.base_loss_fn(
                predictions[0],  # mu
                targets,
                predictions[1]   # var
            )
        else:
            # Standard loss
            full_loss = self.base_loss_fn(predictions, targets, reduction='none')
            loss_per_sample = full_loss.view(full_loss.shape[0], -1).mean(dim=-1)
        
        # Skip HEM during warmup or if requested
        if skip_hem or self.current_epoch < self.warmup_epochs:
            return loss_per_sample.mean()
        
        # Select hard examples
        B = loss_per_sample.shape[0]
        k = max(int(B * self.percentile), self.min_samples)
        k = min(k, B)
        
        _, indices = torch.topk(loss_per_sample, k)
        
        # Compute loss on hard examples only
        hard_loss = loss_per_sample[indices].mean()
        
        return hard_loss


def compute_gaussian_nll(
    z_target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    reduce: bool = True
) -> torch.Tensor:
    """
    Compute Gaussian Negative Log-Likelihood.
    
    For diagonal Gaussian:
      NLL = 0.5 · Σ [log σ² + (x - μ)² / σ² + log(2π)]
    
    Args:
        z_target: Ground truth, shape (B, ...)
        mu: Predicted means, same shape as z_target
        logvar: Predicted log variances, same shape as mu
        reduce: If True, average over all dimensions
        
    Returns:
        nll: Negative log-likelihood
    """
    # Clamp logvar for stability
    logvar = torch.clamp(logvar, -5.0, 5.0)
    
    # Compute precision
    inv_var = torch.exp(-logvar)
    
    # Squared error
    sq_error = (z_target - mu) ** 2
    
    # NLL per element
    nll = 0.5 * (logvar + sq_error * inv_var)
    
    # Add constant (optional, doesn't affect optimization)
    # nll += 0.5 * torch.log(torch.tensor(2 * torch.pi))
    
    if reduce:
        return nll.mean()
    else:
        return nll


class HuberLossWithHEM(nn.Module):
    """
    Huber loss with integrated Hard Example Mining.
    
    Uses Huber loss for robustness to outliers, combined with
    HEM to focus on difficult examples.
    """
    
    def __init__(
        self,
        delta: float = 1.0,
        percentile: float = 0.25,
        warmup_epochs: int = 5
    ):
        super().__init__()
        self.delta = delta
        self.percentile = percentile
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Huber loss with HEM.
        
        Args:
            predictions: Model predictions, shape (B, ...)
            targets: Ground truth, same shape as predictions
            
        Returns:
            loss: Scalar Huber loss on hard examples
        """
        # Compute per-sample Huber loss
        diff = predictions - targets
        abs_diff = torch.abs(diff)
        
        # Huber loss: 0.5 * x² if |x| <= delta, else delta * (|x| - 0.5 * delta)
        quadratic = 0.5 * (diff ** 2)
        linear = self.delta * (abs_diff - 0.5 * self.delta)
        
        loss_per_element = torch.where(abs_diff <= self.delta, quadratic, linear)
        
        # Average over non-batch dimensions
        loss_per_sample = loss_per_element.view(loss_per_element.shape[0], -1).mean(dim=-1)
        
        # Skip HEM during warmup
        if self.current_epoch < self.warmup_epochs:
            return loss_per_sample.mean()
        
        # Select hard examples
        B = loss_per_sample.shape[0]
        k = max(int(B * self.percentile), 4)
        k = min(k, B)
        
        _, indices = torch.topk(loss_per_sample, k)
        
        return loss_per_sample[indices].mean()
