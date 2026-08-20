"""
Probabilistic Specialist Experts (MoS) for HMA-JEPA-MoS.

This module implements 6 specialized CNN-LSTM experts that model
the conditional distribution p(Z_t | Z_c) for different fault types.
Each expert outputs parameters of a diagonal Gaussian distribution.

Experts:
  0: Normal operation
  1: Hydraulic/valve restriction (valve1)
  2: Valve closure (valve2)
  3: Cavitation / other hydraulic
  4: Vibration/imbalance
  5: Unknown/rejection (for zero-day)

Author: MLOps Team
Version: 1.0.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class ExpertConfig:
    """Configuration for probabilistic experts."""
    input_dim: int = 64  # Latent dimension from encoder
    context_length: int = 12  # Context latent sequence length
    target_length: int = 4  # Target latent sequence length
    hidden_dim: int = 128  # CNN/LSTM hidden dimension
    lstm_layers: int = 2
    dropout: float = 0.2
    num_experts: int = 6
    logvar_min: float = -5.0
    logvar_max: float = 5.0


class ProbabilisticExpert(nn.Module):
    """
    Single probabilistic expert using CNN-LSTM architecture.
    
    Models p(Z_t | Z_c) as a diagonal Gaussian with learned
    mean and variance parameters.
    
    Input: Z_c ∈ R^{B × L_c × d} (context latents)
    Output: μ, log σ² ∈ R^{B × L_t × d} (target parameters)
    """
    
    def __init__(self, config):
        super().__init__()
        # Handle both dict and config object
        if isinstance(config, dict):
            self.input_dim = config.get('latent_dim', 64)
            self.context_length = config.get('jepa_context_length', 12)
            self.target_length = config.get('jepa_target_length', 4)
            self.hidden_dim = config.get('expert_hidden', 128)
            self.lstm_layers = config.get('expert_lstm_layers', 2)
            self.dropout = config.get('expert_dropout', 0.2)
            self.num_experts = config.get('num_experts', 6)
            self.logvar_min = config.get('logvar_min', -5.0)
            self.logvar_max = config.get('logvar_max', 5.0)
        else:
            self.input_dim = getattr(config, 'latent_dim', 64)
            self.context_length = getattr(config, 'jepa_context_length', 12)
            self.target_length = getattr(config, 'jepa_target_length', 4)
            self.hidden_dim = getattr(config, 'expert_hidden', 128)
            self.lstm_layers = getattr(config, 'expert_lstm_layers', 2)
            self.dropout = getattr(config, 'expert_dropout', 0.2)
            self.num_experts = getattr(config, 'num_experts', 6)
            self.logvar_min = getattr(config, 'logvar_min', -5.0)
            self.logvar_max = getattr(config, 'logvar_max', 5.0)
        
        # 1D CNN for local temporal feature extraction
        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=self.input_dim,
                out_channels=self.hidden_dim,
                kernel_size=3,
                padding=1,  # Same padding
                bias=False
            ),
            nn.GroupNorm(num_groups=8, num_channels=self.hidden_dim),
            nn.GELU(),
        )
        
        # LSTM for temporal dependency modeling
        self.lstm = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.lstm_layers,
            batch_first=True,
            dropout=self.dropout if self.lstm_layers > 1 else 0.0,
        )
        
        # Dual heads for Gaussian parameters
        self.mu_head = nn.Linear(
            self.hidden_dim,
            self.target_length * self.input_dim
        )
        self.logvar_head = nn.Linear(
            self.hidden_dim,
            self.target_length * self.input_dim
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(
        self,
        z_context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the expert.
        
        Args:
            z_context: Context latents, shape (B, L_c, d)
            
        Returns:
            mu: Mean parameters, shape (B, L_t, d)
            logvar: Log variance parameters, shape (B, L_t, d)
        """
        B, L_c, d = z_context.shape
        
        # CNN expects (B, channels, seq_len)
        z_cnn = z_context.transpose(1, 2)  # (B, d, L_c)
        z_cnn = self.cnn(z_cnn)  # (B, hidden_dim, L_c)
        
        # Permute for LSTM: (B, seq_len, hidden_dim)
        z_lstm = z_cnn.transpose(1, 2)  # (B, L_c, hidden_dim)
        
        # LSTM encoding
        lstm_out, (h_n, c_n) = self.lstm(z_lstm)
        
        # Use last hidden state for prediction
        h_last = h_n[-1]  # (B, hidden_dim)
        
        # Predict Gaussian parameters
        mu_flat = self.mu_head(h_last)  # (B, L_t * d)
        logvar_flat = self.logvar_head(h_last)  # (B, L_t * d)
        
        # Reshape to (B, L_t, d)
        mu = mu_flat.view(B, self.target_length, self.input_dim)
        logvar = logvar_flat.view(B, self.target_length, self.input_dim)
        
        # Clamp logvar for numerical stability
        logvar = torch.clamp(
            logvar,
            self.logvar_min,
            self.logvar_max
        )
        
        return mu, logvar


class MixtureOfSpecialists(nn.Module):
    """
    Mixture of Probabilistic Specialists with shared architecture.
    
    Maintains K independent experts, each specialized for different
    fault types. During training, experts are trained with Hard
    Example Mining (HEM) on their respective fault types.
    
    Attributes:
        experts: ModuleList of K probabilistic experts
        config: Expert configuration
    """
    
    def __init__(self, config):
        super().__init__()
        # Handle both dict and config object
        if isinstance(config, dict):
            self.latent_dim = config.get('latent_dim', 64)
            self.context_length = config.get('jepa_context_length', 12)
            self.target_length = config.get('jepa_target_length', 4)
            self.expert_hidden = config.get('expert_hidden', 128)
            self.lstm_layers = config.get('expert_lstm_layers', 2)
            self.dropout = config.get('expert_dropout', 0.2)
            self.num_experts = config.get('num_experts', 6)
            self.logvar_min = config.get('logvar_min', -5.0)
            self.logvar_max = config.get('logvar_max', 5.0)
        else:
            self.latent_dim = getattr(config, 'latent_dim', 64)
            self.context_length = getattr(config, 'jepa_context_length', 12)
            self.target_length = getattr(config, 'jepa_target_length', 4)
            self.expert_hidden = getattr(config, 'expert_hidden', 128)
            self.lstm_layers = getattr(config, 'expert_lstm_layers', 2)
            self.dropout = getattr(config, 'expert_dropout', 0.2)
            self.num_experts = getattr(config, 'num_experts', 6)
            self.logvar_min = getattr(config, 'logvar_min', -5.0)
            self.logvar_max = getattr(config, 'logvar_max', 5.0)
        
        # Create expert config dict for individual experts
        expert_config = {
            'latent_dim': self.latent_dim,
            'context_length': self.context_length,
            'target_length': self.target_length,
            'hidden_dim': self.expert_hidden,
            'lstm_layers': self.lstm_layers,
            'dropout': self.dropout,
            'num_experts': self.num_experts,
            'logvar_min': self.logvar_min,
            'logvar_max': self.logvar_max,
        }
        
        # Create K independent experts
        self.experts = nn.ModuleList([
            ProbabilisticExpert(expert_config)
            for _ in range(self.num_experts)
        ])
        
        # Expert metadata (for interpretation)
        self.expert_names = [
            "normal",
            "valve_restriction",
            "valve_closure",
            "cavitation",
            "vibration",
            "unknown"
        ]
    
    def forward(
        self,
        z_context: torch.Tensor,
        expert_indices: Optional[List[int]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through all experts or selected subset.
        
        Args:
            z_context: Context latents, shape (B, L_c, d)
            expert_indices: Optional list of expert indices to compute.
                           If None, computes all experts.
                           
        Returns:
            mu_all: Mean parameters for all experts, shape (B, K, L_t, d)
            logvar_all: Log variance for all experts, shape (B, K, L_t, d)
        """
        B = z_context.shape[0]
        L_t = self.target_length
        d = self.latent_dim
        
        if expert_indices is None:
            expert_indices = list(range(self.num_experts))
        
        # Initialize output tensors
        mu_all = torch.zeros(
            B, self.num_experts, L_t, d,
            device=z_context.device,
            dtype=z_context.dtype
        )
        logvar_all = torch.zeros(
            B, self.num_experts, L_t, d,
            device=z_context.device,
            dtype=z_context.dtype
        )
        
        # Compute forward pass for selected experts
        for k in expert_indices:
            mu_k, logvar_k = self.experts[k](z_context)
            mu_all[:, k, :, :] = mu_k
            logvar_all[:, k, :, :] = logvar_k
        
        return mu_all, logvar_all
    
    def get_expert_nll(
        self,
        z_target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        reduce: bool = True
    ) -> torch.Tensor:
        """
        Compute Gaussian Negative Log-Likelihood for expert outputs.
        
        Args:
            z_target: True target latents, shape (B, L_t, d)
            mu: Predicted means, shape (B, K, L_t, d)
            logvar: Predicted log variances, shape (B, K, L_t, d)
            reduce: If True, average over L_t and d dimensions
            
        Returns:
            nll: Negative log-likelihood, shape (B, K) if reduce=True,
                 else (B, K, L_t, d)
        """
        # Expand z_target for broadcasting: (B, 1, L_t, d)
        B, L_t, d = z_target.shape
        z_expanded = z_target.unsqueeze(1)  # (B, 1, L_t, d)
        
        # Compute squared error: (B, K, L_t, d)
        sq_error = (z_expanded - mu) ** 2
        
        # Compute NLL per dimension
        # NLL = 0.5 * [log σ² + (x - μ)² / σ² + log(2π)]
        inv_var = torch.exp(-logvar)  # 1/σ²
        nll_per_dim = 0.5 * (
            logvar + sq_error * inv_var + torch.log(torch.tensor(2 * torch.pi))
        )
        
        if reduce:
            # Average over L_t and d dimensions
            nll = nll_per_dim.sum(dim=[2, 3])  # (B, K)
        else:
            nll = nll_per_dim  # (B, K, L_t, d)
        
        return nll
    
    def sample(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Sample from the predictive distribution.
        
        Args:
            mu: Mean parameters, shape (B, K, L_t, d)
            logvar: Log variance parameters, shape (B, K, L_t, d)
            temperature: Sampling temperature (1.0 = standard)
            
        Returns:
            samples: Samples from distribution, shape (B, K, L_t, d)
        """
        std = torch.exp(0.5 * logvar) * temperature
        noise = torch.randn_like(std)
        samples = mu + std * noise
        return samples


def gaussian_nll_loss(
    z_target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute Gaussian Negative Log-Likelihood loss.
    
    This is the primary loss function for training probabilistic experts.
    Implements numerically stable computation of:
        L = E[0.5 * (log σ² + (x - μ)² / σ² + log(2π))]
    
    Args:
        z_target: Ground truth target latents, shape (B, L_t, d)
        mu: Predicted means, shape (B, K, L_t, d) or (B, L_t, d)
        logvar: Predicted log variances, same shape as mu
        mask: Optional mask for valid timesteps, shape (B, L_t) or broadcastable
        eps: Small constant for numerical stability
        
    Returns:
        loss: Scalar NLL loss (averaged over batch and dimensions)
    """
    # Ensure mu and logvar have same shape
    if mu.dim() == 3 and z_target.dim() == 3:
        # Single expert case: (B, L_t, d)
        pass
    elif mu.dim() == 4 and z_target.dim() == 3:
        # Multi-expert case: (B, K, L_t, d) vs (B, L_t, d)
        z_target = z_target.unsqueeze(1)  # (B, 1, L_t, d)
    
    # Clamp logvar for stability
    logvar = torch.clamp(logvar, -5.0, 5.0)
    
    # Compute precision (1/variance)
    inv_var = torch.exp(-logvar)
    
    # Squared error
    sq_error = (z_target - mu) ** 2
    
    # NLL per element
    nll = 0.5 * (logvar + sq_error * inv_var)
    
    # Add constant term (can be omitted for optimization)
    # nll += 0.5 * torch.log(torch.tensor(2 * torch.pi))
    
    # Apply mask if provided
    if mask is not None:
        while mask.dim() < nll.dim():
            mask = mask.unsqueeze(-1)
        nll = nll * mask.float()
        normalizer = mask.sum() + eps
    else:
        normalizer = nll.numel()
    
    # Average loss
    loss = nll.sum() / normalizer
    
    return loss


class HardExampleMiner:
    """
    Hard Example Mining (HEM) for expert training.
    
    Selects the top-k hardest examples per fault type based on
    loss magnitude. Includes warmup period to stabilize initial training.
    
    Attributes:
        percentile: Percentile of hardest examples to keep (0.2-0.3)
        warmup_epochs: Number of epochs to skip HEM
        min_samples: Minimum samples to retain after HEM
    """
    
    def __init__(
        self,
        percentile: float = 0.25,
        warmup_epochs: int = 5,
        min_samples: int = 8
    ):
        self.percentile = percentile
        self.warmup_epochs = warmup_epochs
        self.min_samples = min_samples
        self.current_epoch = 0
    
    def step(self):
        """Increment epoch counter."""
        self.current_epoch += 1
    
    def select_hard_examples(
        self,
        losses: torch.Tensor,
        labels: torch.Tensor,
        fault_types: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Select hard examples based on loss values.
        
        Args:
            losses: Per-sample losses, shape (B,)
            labels: Sample labels (0=normal, 1=anomaly), shape (B,)
            fault_types: Optional fault type indices, shape (B,)
            
        Returns:
            mask: Boolean mask of selected examples, shape (B,)
        """
        B = losses.shape[0]
        
        # Skip HEM during warmup
        if self.current_epoch < self.warmup_epochs:
            return torch.ones(B, dtype=torch.bool, device=losses.device)
        
        # Determine number of samples to keep
        k = max(int(B * self.percentile), self.min_samples)
        k = min(k, B)
        
        # Select top-k hardest examples
        _, indices = torch.topk(losses, k)
        
        # Create mask
        mask = torch.zeros(B, dtype=torch.bool, device=losses.device)
        mask[indices] = True
        
        return mask
    
    def compute_hem_loss(
        self,
        losses: torch.Tensor,
        labels: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute loss with Hard Example Mining.
        
        Args:
            losses: Per-sample losses, shape (B,)
            labels: Sample labels, shape (B,)
            reduction: Reduction method ('mean', 'sum', 'none')
            
        Returns:
            hem_loss: Loss computed on hard examples only
        """
        mask = self.select_hard_examples(losses, labels)
        
        if mask.sum() == 0:
            # Fallback if no examples selected
            return losses.mean() if reduction == 'mean' else losses.sum()
        
        hard_losses = losses[mask]
        
        if reduction == 'mean':
            return hard_losses.mean()
        elif reduction == 'sum':
            return hard_losses.sum()
        else:
            # Return per-sample losses with zeros for non-hard examples
            result = torch.zeros_like(losses)
            result[mask] = hard_losses
            return result
