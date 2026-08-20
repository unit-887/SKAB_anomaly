"""
Hierarchical Memory Router with Gumbel-Softmax routing.

This module implements the routing mechanism that directs inputs
to appropriate specialist experts based on learned representations.
Features:
  - Bidirectional GRU for temporal context aggregation
  - Hierarchical routing: macro class → expert within class
  - Gumbel-Softmax for differentiable discrete routing during training
  - Evidential uncertainty quantification
  - Load balancing loss for expert utilization

Author: MLOps Team
Version: 1.0.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class RouterConfig:
    """Configuration for the hierarchical memory router."""
    input_dim: int = 64  # Latent dimension from encoder
    latent_length: int = 16  # Full latent sequence length
    hidden_dim: int = 128  # GRU hidden dimension
    num_macro_classes: int = 4  # M: macro fault categories
    num_experts: int = 6  # K: total experts
    dropout: float = 0.2
    gumbel_tau_init: float = 1.0  # Initial Gumbel temperature
    gumbel_tau_final: float = 0.1  # Final Gumbel temperature
    gumbel_anneal_rate: float = 0.0001  # Temperature annealing rate
    top_k: int = 2  # Number of active experts during inference
    load_balance_weight: float = 0.01  # λ_b for load balancing loss
    focal_gamma: float = 2.0  # Focal loss focusing parameter
    focal_alpha: float = 0.5  # Focal loss class weighting


class HierarchicalMemoryRouter(nn.Module):
    """
    Hierarchical Memory Router with Gumbel-Softmax routing.
    
    Routes input latents to appropriate specialist experts using
    a two-level hierarchy:
      1. Macro class prediction (coarse fault category)
      2. Expert selection within macro class (fine-grained)
    
    Architecture:
      Input: Z ∈ R^{B × L × d}
      → Bidirectional GRU → h ∈ R^{B × 2*hidden}
      → Macro head: Linear → ReLU → Dropout → Linear → (B, M)
      → Expert head: Linear → ReLU → Dropout → Linear → (B, K)
      → Uncertainty head: Linear → ReLU → LayerNorm → Linear → Sigmoid → (B, 1)
    
    Attributes:
        config: Router configuration
        gru: Bidirectional GRU for temporal aggregation
        macro_head: MLP for macro class prediction
        expert_head: MLP for expert selection
        uncertainty_head: MLP for evidential uncertainty
    """
    
    def __init__(self, config: RouterConfig):
        super().__init__()
        self.config = config
        
        # Bidirectional GRU for temporal context
        self.gru = nn.GRU(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.0
        )
        
        # Combined hidden dimension (bidirectional)
        combined_dim = config.hidden_dim * 2
        
        # Macro class head (M outputs)
        self.macro_head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_macro_classes)
        )
        
        # Expert selection head (K outputs)
        self.expert_head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, config.num_experts)
        )
        
        # Evidential uncertainty head
        self.uncertainty_head = nn.Sequential(
            nn.Linear(combined_dim, 16),
            nn.ReLU(),
            nn.LayerNorm(16),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
        # Gumbel-Softmax temperature
        self.register_buffer('gumbel_tau', torch.tensor(config.gumbel_tau_init))
        
        # Expert-to-macro mapping (which experts belong to which macro class)
        # Default: 4 macro classes, 6 experts
        # Macro 0: Normal (expert 0)
        # Macro 1: Valve faults (experts 1, 2)
        # Macro 2: Hydraulic faults (expert 3)
        # Macro 3: Other faults (experts 4, 5)
        self.expert_to_macro = torch.tensor([0, 1, 1, 2, 3, 3], dtype=torch.long)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.GRU)):
                if isinstance(module, nn.GRU):
                    for name, param in module.named_parameters():
                        if 'weight_ih' in name:
                            nn.init.xavier_uniform_(param)
                        elif 'weight_hh' in name:
                            nn.init.orthogonal_(param)
                        elif 'bias' in name:
                            nn.init.zeros_(param)
                else:
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
    
    def forward(
        self,
        z_latent: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the router.
        
        Args:
            z_latent: Input latents from encoder, shape (B, L, d)
            deterministic: If True, use argmax instead of Gumbel-Softmax
            
        Returns:
            macro_logits: Raw logits for macro classes, (B, M)
            expert_logits: Raw logits for experts, (B, K)
            uncertainty: Evidential uncertainty scores, (B, 1)
        """
        B = z_latent.shape[0]
        
        # Pass through bidirectional GRU
        gru_out, h_n = self.gru(z_latent)  # h_n shape: (num_layers * 2, B, hidden_dim)
        
        # Concatenate forward and backward final hidden states
        # For 1-layer bidirectional GRU: h_n shape is (2, B, hidden_dim)
        # h_n[0] = forward layer 0, h_n[1] = backward layer 0
        if self.gru.num_layers == 1:
            h_forward = h_n[0, :, :]  # Forward
            h_backward = h_n[1, :, :]  # Backward
        else:
            # For multi-layer: last layer forward/backward
            h_forward = h_n[-2, :, :]  # Last layer forward
            h_backward = h_n[-1, :, :]  # Last layer backward
        
        h_combined = torch.cat([h_forward, h_backward], dim=-1)  # (B, 2*hidden)
        
        # Compute heads
        macro_logits = self.macro_head(h_combined)  # (B, M)
        expert_logits = self.expert_head(h_combined)  # (B, K)
        uncertainty = self.uncertainty_head(h_combined)  # (B, 1)
        
        return macro_logits, expert_logits, uncertainty
    
    def gumbel_softmax_routing(
        self,
        z_latent: torch.Tensor,
        tau: float = 1.0,
        training: bool = True
    ) -> torch.Tensor:
        """
        Apply Gumbel-Softmax routing for training.
        
        Args:
            z_latent: Input latents from encoder, shape (B, L, d)
            tau: Temperature parameter
            training: If True, apply Gumbel noise
            
        Returns:
            expert_probs: Routing probabilities with Gumbel-Softmax, shape (B, K)
        """
        B = z_latent.shape[0]
        
        # Pass through bidirectional GRU
        _, h_n = self.gru(z_latent)
        
        if self.gru.num_layers == 1:
            h_forward = h_n[0, :, :]
            h_backward = h_n[1, :, :]
        else:
            h_forward = h_n[-2, :, :]
            h_backward = h_n[-1, :, :]
        
        h_combined = torch.cat([h_forward, h_backward], dim=-1)
        
        # Get expert logits
        expert_logits = self.expert_head(h_combined)  # (B, K)
        
        if training:
            # Apply Gumbel-Softmax
            expert_probs = self._gumbel_softmax(expert_logits, tau=tau)
        else:
            # Use softmax without Gumbel noise
            expert_probs = F.softmax(expert_logits, dim=-1)
        
        return expert_probs
    
    def _gumbel_softmax(
        self,
        logits: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False
    ) -> torch.Tensor:
        """
        Apply Gumbel-Softmax trick for differentiable categorical sampling.
        
        Args:
            logits: Unnormalized log probabilities, shape (B, K)
            tau: Temperature parameter (higher = more uniform)
            hard: If True, return one-hot discretized output
            
        Returns:
            samples: Gumbel-Softmax samples, shape (B, K)
        """
        # Sample Gumbel noise
        gumbel_noise = self._sample_gumbel(logits.shape, logits.device, logits.dtype)
        
        # Add noise and scale by temperature
        y_logits = (logits + gumbel_noise) / tau
        
        # Softmax
        y_soft = F.softmax(y_logits, dim=-1)
        
        if hard:
            # Straight-through estimator
            index = torch.max(y_soft, dim=-1, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            # Return hard sample with soft gradients
            return y_hard - y_soft.detach() + y_soft
        else:
            return y_soft
    
    def _sample_gumbel(
        self,
        shape: torch.Size,
        device: torch.device,
        dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Sample from standard Gumbel distribution.
        
        Uses inverse transform sampling: G = -log(-log(U))
        where U ~ Uniform(0, 1).
        
        Args:
            shape: Shape of samples to generate
            device: Device for samples
            dtype: Data type for samples
            
        Returns:
            gumbel_noise: Samples from Gumbel(0, 1)
        """
        U = torch.rand(shape, device=device, dtype=dtype)
        # Avoid log(0) by clamping
        U = torch.clamp(U, min=1e-8, max=1.0 - 1e-8)
        gumbel_noise = -torch.log(-torch.log(U))
        return gumbel_noise
    
    def _compute_load_balance(
        self,
        expert_probs: torch.Tensor,
        expert_logits: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute load balancing metrics for the router.
        
        Load balancing encourages uniform expert utilization to prevent
        collapse where all inputs route to a single expert.
        
        Metrics:
          - f_k: Fraction of batch routed to expert k (hard assignment)
          - P_k: Average routing probability for expert k (soft assignment)
          - balance_loss: K * Σ_k f_k * P_k (minimize for balance)
        
        Args:
            expert_probs: Routing probabilities, shape (B, K)
            expert_logits: Raw expert logits, shape (B, K)
            
        Returns:
            Dictionary with load balancing metrics
        """
        B, K = expert_probs.shape
        
        # Hard assignment: which expert was selected for each sample
        _, expert_selection = torch.max(expert_probs, dim=-1)  # (B,)
        
        # f_k: fraction of batch assigned to each expert
        f = torch.zeros(K, device=expert_probs.device, dtype=expert_probs.dtype)
        for k in range(K):
            f[k] = (expert_selection == k).sum().float() / B
        
        # P_k: average probability assigned to each expert
        P = expert_probs.mean(dim=0)  # (K,)
        
        # Balance loss: encourage f_k ≈ P_k ≈ 1/K
        # L_balance = K * Σ_k f_k * P_k
        balance_loss = K * torch.sum(f * P)
        
        # Entropy of routing distribution (higher = more balanced)
        entropy = -torch.sum(expert_probs * torch.log(expert_probs + 1e-8), dim=-1).mean()
        
        return {
            'fraction_assigned': f,  # (K,)
            'avg_probability': P,  # (K,)
            'balance_loss': balance_loss,  # scalar
            'entropy': entropy  # scalar
        }
    
    def anneal_temperature(self, step: int):
        """
        Anneal Gumbel-Softmax temperature over training steps.
        
        Exponentially decays temperature from tau_init to tau_final.
        
        Args:
            step: Current training step
        """
        tau = self.config.gumbel_tau_init * (
            (self.config.gumbel_tau_final / self.config.gumbel_tau_init) ** 
            (step / 10000.0)
        )
        tau = max(tau, self.config.gumbel_tau_final)
        self.gumbel_tau.fill_(tau)
    
    def compute_routing_loss(
        self,
        router_output: Dict[str, torch.Tensor],
        macro_labels: Optional[torch.Tensor] = None,
        expert_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute routing losses including classification and load balancing.
        
        Args:
            router_output: Output dictionary from forward pass
            macro_labels: Ground truth macro class labels, shape (B,)
            expert_labels: Ground truth expert labels, shape (B,)
            
        Returns:
            Dictionary with loss components:
                - macro_ce: Cross-entropy loss for macro classification
                - expert_focal: Focal loss for expert selection
                - load_balance: Load balancing loss
                - total: Weighted sum of all losses
        """
        macro_logits = router_output['macro_logits']
        expert_logits = router_output['expert_logits']
        load_balance = router_output['load_balance']
        
        losses = {}
        
        # Macro classification loss (standard cross-entropy)
        if macro_labels is not None:
            losses['macro_ce'] = F.cross_entropy(
                macro_logits,
                macro_labels,
                reduction='mean'
            )
        else:
            losses['macro_ce'] = torch.tensor(0.0, device=macro_logits.device)
        
        # Expert selection loss (focal loss for hard examples)
        if expert_labels is not None:
            losses['expert_focal'] = self._focal_loss(
                expert_logits,
                expert_labels,
                gamma=self.config.focal_gamma,
                alpha=self.config.focal_alpha
            )
        else:
            losses['expert_focal'] = torch.tensor(0.0, device=expert_logits.device)
        
        # Load balancing loss
        losses['load_balance'] = load_balance['balance_loss']
        
        # Total weighted loss
        losses['total'] = (
            losses['macro_ce'] +
            losses['expert_focal'] +
            self.config.load_balance_weight * losses['load_balance']
        )
        
        return losses
    
    def _focal_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        gamma: float = 2.0,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """
        Compute Focal Loss for handling class imbalance.
        
        Focal Loss down-weights easy examples and focuses on hard ones:
            FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
        
        Args:
            logits: Raw logits, shape (B, K)
            targets: Class indices, shape (B,)
            gamma: Focusing parameter (γ). Higher = more focus on hard examples
            alpha: Class weighting factor (α)
            
        Returns:
            focal_loss: Scalar focal loss value
        """
        # Compute softmax probabilities
        probs = F.softmax(logits, dim=-1)  # (B, K)
        
        # Gather probabilities for target classes
        B = targets.shape[0]
        target_probs = probs.gather(1, targets.unsqueeze(-1)).squeeze(-1)  # (B,)
        
        # Compute focal weight: (1 - p_t)^γ
        focal_weight = (1.0 - target_probs) ** gamma
        
        # Compute cross-entropy: -log(p_t)
        ce_loss = -torch.log(target_probs + 1e-8)
        
        # Apply focal weighting and class balancing
        focal_loss = alpha * focal_weight * ce_loss
        
        # Average over batch
        return focal_loss.mean()
    
    def compute_evidential_uncertainty(
        self,
        expert_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute evidential uncertainty from expert logits.
        
        Uses Dirichlet distribution parameters derived from logits:
          e_k = softplus(a_k)  (evidence)
          α_k = e_k + 1        (Dirichlet parameters)
          S = Σ_k α_k          (total evidence)
          u = K / S            (uncertainty)
        
        Args:
            expert_logits: Raw expert logits, shape (B, K)
            
        Returns:
            uncertainty: Uncertainty scores, shape (B, 1)
            dirichlet_params: Dirichlet α parameters, shape (B, K)
        """
        # Compute evidence: e_k = softplus(a_k)
        evidence = F.softplus(expert_logits)  # (B, K)
        
        # Dirichlet parameters: α_k = e_k + 1
        dirichlet_params = evidence + 1.0  # (B, K)
        
        # Total evidence: S = Σ_k α_k
        S = dirichlet_params.sum(dim=-1, keepdim=True)  # (B, 1)
        
        # Uncertainty: u = K / S
        K = self.config.num_experts
        uncertainty = K / (S + 1e-8)  # (B, 1)
        
        return uncertainty, dirichlet_params


def create_router(
    input_dim: int = 64,
    latent_length: int = 16,
    hidden_dim: int = 128,
    num_macro_classes: int = 4,
    num_experts: int = 6,
    **kwargs
) -> HierarchicalMemoryRouter:
    """
    Factory function to create a HierarchicalMemoryRouter.
    
    Args:
        input_dim: Input latent dimension
        latent_length: Latent sequence length
        hidden_dim: GRU hidden dimension
        num_macro_classes: Number of macro fault categories
        num_experts: Number of specialist experts
        **kwargs: Additional RouterConfig parameters
        
    Returns:
        router: Configured HierarchicalMemoryRouter instance
    """
    config = RouterConfig(
        input_dim=input_dim,
        latent_length=latent_length,
        hidden_dim=hidden_dim,
        num_macro_classes=num_macro_classes,
        num_experts=num_experts,
        **kwargs
    )
    return HierarchicalMemoryRouter(config)
