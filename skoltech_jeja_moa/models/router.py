"""
Hierarchical Memory Router with Uncertainty-Aware Gating.

This module implements the routing mechanism for the Mixture of Agents (MoA)
architecture. It uses a recurrent memory layer (GRU/LSTM) to track the temporal
state of the water circuit and employs Gumbel-Softmax for differentiable sparse
Top-K expert selection. Epistemic uncertainty is injected into the final anomaly
score to enable zero-day fault detection.

Key Components:
    1. Recurrent Memory Layer: Tracks temporal state across windows
    2. Gumbel-Softmax Gating: Differentiable sparse expert selection
    3. Uncertainty Injection: Epistemic uncertainty for novel fault detection
    4. Hierarchical Routing: Multi-level decision making

Mathematical Formulation:
    Memory Update:
        h_t = GRU(Z_t, h_{t-1})
    
    Gate Computation:
        g = softmax(gumbel_softmax(W_g * h_t + b_g, τ))
    
    Sparse Top-K Selection:
        K = topk_indices(g, k)
        g_sparse = hard_concrete(g, K)
    
    Expert Weighting:
        y_final = Σ_{k∈K} g_k * E_k(Z) + σ_uncertainty
    
    Uncertainty Estimation:
        σ² = variance_multiple_forward_passes(Z)  # MC Dropout style
        y_calibrated = y_final + λ * σ
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, List
import math


class GumbelSoftmaxSampler:
    """
    Gumbel-Softmax sampler for differentiable categorical sampling.
    
    Enables backpropagation through discrete sampling operations using
    the reparameterization trick with Gumbel noise.
    
    Mathematical Formulation:
        g_i = -log(-log(U_i)) where U_i ~ Uniform(0, 1)
        y_i = exp((log(π_i) + g_i) / τ) / Σ_j exp((log(π_j) + g_j) / τ)
        
        where:
            π = categorical probabilities (logits)
            τ = temperature (lower = more discrete)
    
    As τ → 0, approaches argmax (discrete selection)
    As τ → ∞, approaches uniform distribution
    """
    
    def __init__(self, temperature: float = 1.0, anneal_rate: float = 0.0001) -> None:
        """
        Initialize Gumbel-Softmax sampler.
        
        Args:
            temperature: Initial sampling temperature.
            anneal_rate: Rate of temperature decay per step.
        """
        self.temperature: float = temperature
        self.anneal_rate: float = anneal_rate
        self.min_temperature: float = 0.1
    
    def sample(
        self, 
        logits: torch.Tensor, 
        hard: bool = False
    ) -> torch.Tensor:
        """
        Sample from categorical distribution using Gumbel-Softmax.
        
        Args:
            logits: Unnormalized log-probabilities of shape (..., K).
            hard: If True, return one-hot discretized output.
        
        Returns:
            Sampled tensor of same shape as logits.
        """
        # Generate Gumbel noise
        uniform_noise: torch.Tensor = torch.rand_like(logits)
        gumbel_noise: torch.Tensor = -torch.log(-torch.log(uniform_noise + 1e-20) + 1e-20)
        
        # Apply Gumbel-Softmax
        y_soft: torch.Tensor = F.softmax((logits + gumbel_noise) / self.temperature, dim=-1)
        
        if hard:
            # Straight-through estimator: one-hot forward, soft backward
            index: torch.Tensor = y_soft.max(dim=-1, keepdim=True)[1]
            y_hard: torch.Tensor = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            
            # Stop gradient on hard, add soft for gradients
            return y_hard - y_soft.detach() + y_soft
        else:
            return y_soft
    
    def step(self) -> None:
        """Anneal temperature."""
        self.temperature = max(
            self.min_temperature,
            self.temperature * (1.0 - self.anneal_rate)
        )
    
    def reset_temperature(self, temperature: float) -> None:
        """Reset to specific temperature."""
        self.temperature = temperature


class HierarchicalMemoryRouter(nn.Module):
    """
    Hierarchical Memory Router with GRU-based temporal tracking.
    
    Maintains a hidden state that tracks the temporal evolution of the
    water circuit system, enabling context-aware expert selection across
    time windows.
    
    Architecture:
        Input: Z ∈ ℝ^(B×T×d) from JEPA encoder
        
        Memory Update:
            h_0 = init_state(B, d_hidden)
            for t in 1..T:
                h_t = GRU(Z_t, h_{t-1})
        
        Gate Computation:
            gate_logits = MLP(h_T)
            expert_weights = GumbelSoftmax(gate_logits)
        
        Output:
            weights: (B, num_experts) sparse probability distribution
            memory_state: (B, d_hidden) for next window
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_experts: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        top_k: int = 2,
        gumbel_temperature: float = 1.0,
        gumbel_anneal_rate: float = 0.0001
    ) -> None:
        """
        Initialize hierarchical memory router.
        
        Args:
            input_dim: Dimension of input latents from JEPA encoder.
            hidden_dim: Hidden dimension of GRU memory layer.
            num_experts: Total number of experts in MoA.
            num_layers: Number of GRU layers.
            dropout: Dropout rate in GRU.
            bidirectional: Whether to use bidirectional GRU.
            top_k: Number of experts to select (sparse routing).
            gumbel_temperature: Initial Gumbel-Softmax temperature.
            gumbel_anneal_rate: Temperature annealing rate.
        """
        super().__init__()
        
        self.input_dim: int = input_dim
        self.hidden_dim: int = hidden_dim
        self.num_experts: int = num_experts
        self.top_k: int = min(top_k, num_experts)
        
        # GRU memory layer for temporal tracking
        self.memory_gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # Compute effective hidden dim (doubled if bidirectional)
        gru_output_dim: int = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Gate network: maps memory state to expert weights
        self.gate_network = nn.Sequential(
            nn.Linear(gru_output_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_experts)  # Logits for each expert
        )
        
        # Gumbel-Softmax sampler for differentiable selection
        self.gumbel_sampler = GumbelSoftmaxSampler(
            temperature=gumbel_temperature,
            anneal_rate=gumbel_anneal_rate
        )
        
        # Learnable bias for exploration
        self.expert_bias = nn.Parameter(torch.zeros(num_experts))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize router weights."""
        for name, param in self.memory_gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        
        for module in self.gate_network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self, 
        latent: torch.Tensor,
        prev_memory: Optional[torch.Tensor] = None,
        hard_selection: bool = False,
        return_probs: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Route input through memory to expert weights.
        
        Args:
            latent: Input tensor of shape (B, T, d) from JEPA encoder.
            prev_memory: Optional previous memory state of shape (num_layers, B, hidden_dim).
                        If None, initializes to zeros.
            hard_selection: If True, use hard Gumbel-Softmax (one-hot).
            return_probs: If True, return full probability distribution.
        
        Returns:
            Dictionary containing:
                - weights: Sparse expert weights of shape (B, num_experts).
                - selected_experts: Indices of top-k selected experts (B, k).
                - memory_state: Updated memory state for next window.
                - gate_logits: Raw gate logits before softmax.
                - entropy: Entropy of weight distribution (uncertainty measure).
        """
        B, T, d = latent.shape
        device: torch.device = latent.device
        
        # Pass through GRU memory
        if prev_memory is None:
            # Initialize memory to zeros
            num_directions: int = 2 if self.memory_gru.bidirectional else 1
            prev_memory = torch.zeros(
                self.memory_gru.num_layers * num_directions,
                B,
                self.hidden_dim,
                device=device
            )
        
        # GRU forward pass
        _, memory_state = self.memory_gru(latent, prev_memory)
        # memory_state: (num_layers * num_directions, B, hidden_dim)
        
        # Use final layer's memory state for gating
        if self.memory_gru.bidirectional:
            # Concatenate forward and backward final states
            memory_flat = memory_state.view(self.memory_gru.num_layers, 2, B, self.hidden_dim)
            final_memory = memory_flat[-1].transpose(0, 1).contiguous().view(B, -1)
        else:
            final_memory = memory_state[-1, :, :]  # (B, hidden_dim)
        
        # Compute gate logits
        gate_logits: torch.Tensor = self.gate_network(final_memory)  # (B, num_experts)
        gate_logits = gate_logits + self.expert_bias  # Add learnable bias
        
        # Apply Gumbel-Softmax for differentiable sampling
        weights: torch.Tensor = self.gumbel_sampler.sample(
            gate_logits, 
            hard=hard_selection
        )
        
        # Enforce sparsity via Top-K selection
        if self.top_k < self.num_experts:
            # Get top-k indices
            top_values, top_indices = torch.topk(weights, k=self.top_k, dim=-1)
            
            # Create sparse mask
            sparse_weights: torch.Tensor = torch.zeros_like(weights)
            sparse_weights.scatter_(-1, top_indices, top_values)
            
            # Re-normalize to sum to 1
            sparse_weights = sparse_weights / (sparse_weights.sum(dim=-1, keepdim=True) + 1e-10)
            weights = sparse_weights
        
        # Compute entropy as uncertainty measure
        # H(p) = -Σ p_i * log(p_i)
        eps: float = 1e-10
        entropy: torch.Tensor = -(weights * torch.log(weights + eps)).sum(dim=-1)  # (B,)
        
        result: Dict[str, torch.Tensor] = {
            'weights': weights,  # (B, num_experts)
            'selected_experts': top_indices if self.top_k < self.num_experts else None,
            'memory_state': memory_state,
            'gate_logits': gate_logits,
            'entropy': entropy
        }
        
        if return_probs:
            # Also return soft probabilities before hard selection
            soft_probs: torch.Tensor = F.softmax(gate_logits, dim=-1)
            result['soft_probs'] = soft_probs
        
        return result
    
    def get_gumbel_temperature(self) -> float:
        """Get current Gumbel-Softmax temperature."""
        return self.gumbel_sampler.temperature
    
    def anneal_temperature(self) -> None:
        """Perform one step of temperature annealing."""
        self.gumbel_sampler.step()
    
    @torch.no_grad()
    def get_expert_usage_stats(
        self, 
        weights: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute statistics about expert usage.
        
        Args:
            weights: Expert weight tensor of shape (batch_steps, num_experts).
        
        Returns:
            Dictionary with usage statistics.
        """
        # Average weight per expert
        avg_weights: torch.Tensor = weights.mean(dim=0)
        
        # Selection frequency (how often each expert is in top-k)
        if self.top_k < self.num_experts:
            _, top_indices = torch.topk(weights, k=self.top_k, dim=-1)
            selection_counts = torch.bincount(
                top_indices.flatten(), 
                minlength=self.num_experts
            ).float()
            selection_freq = selection_counts / weights.shape[0]
        else:
            selection_freq = torch.ones(self.num_experts) / self.num_experts
        
        # Entropy of average distribution
        avg_entropy = -(avg_weights * torch.log(avg_weights + 1e-10)).sum().item()
        
        return {
            'avg_weights': avg_weights.tolist(),
            'selection_frequency': selection_freq.tolist(),
            'avg_entropy': avg_entropy,
            'dominant_expert': int(avg_weights.argmax().item()),
            'expert_diversity': 1.0 - (avg_entropy / math.log(self.num_experts))
        }


class UncertaintyAwareGate(nn.Module):
    """
    Uncertainty-aware gating mechanism for epistemic uncertainty injection.
    
    Estimates model uncertainty through multiple stochastic forward passes
    and injects this uncertainty into the final anomaly score to improve
    detection of zero-day (previously unseen) faults.
    
    Mathematical Formulation:
        Epistemic Uncertainty:
            σ²_epistemic = Var[{f(Z, θ_i)} for i in 1..N]
            
            where θ_i are different dropout masks
        
        Calibrated Score:
            y_calibrated = y_base + λ * σ_epistemic
        
        where λ controls uncertainty contribution
    """
    
    def __init__(
        self,
        input_dim: int,
        num_mc_samples: int = 10,
        dropout_rate: float = 0.1,
        uncertainty_scale: float = 0.5
    ) -> None:
        """
        Initialize uncertainty-aware gate.
        
        Args:
            input_dim: Dimension of input features.
            num_mc_samples: Number of Monte Carlo samples for uncertainty.
            dropout_rate: Dropout rate for MC dropout.
            uncertainty_scale: Scaling factor λ for uncertainty injection.
        """
        super().__init__()
        
        self.input_dim: int = input_dim
        self.num_mc_samples: int = num_mc_samples
        self.dropout_rate: float = dropout_rate
        self.uncertainty_scale: float = uncertainty_scale
        
        # Uncertainty estimation network
        self.uncertainty_net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(input_dim // 2, 1),
            nn.Softplus()  # Ensure positive uncertainty
        )
    
    def forward(
        self, 
        latent: torch.Tensor,
        base_scores: torch.Tensor,
        training: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Inject epistemic uncertainty into anomaly scores.
        
        Args:
            latent: Input tensor of shape (B, T, d) or (B, d).
            base_scores: Base anomaly scores of shape (B, 1) or (B,).
            training: Whether in training mode.
        
        Returns:
            Dictionary containing:
                - calibrated_scores: Scores with uncertainty injection.
                - uncertainty: Estimated epistemic uncertainty.
                - mc_samples: Individual MC sample outputs (for analysis).
        """
        # Handle temporal vs sequence-level input
        if latent.dim() == 3:
            # Temporal: aggregate to sequence level
            latent_agg = latent.mean(dim=1)  # (B, d)
        else:
            latent_agg = latent
        
        B = latent_agg.shape[0]
        
        if training:
            # Monte Carlo dropout for uncertainty estimation
            mc_outputs: List[torch.Tensor] = []
            
            for _ in range(self.num_mc_samples):
                # Enable dropout in training mode
                unc_estimate = self.uncertainty_net(latent_agg)  # (B, 1)
                mc_outputs.append(unc_estimate)
            
            # Stack MC samples
            mc_stack: torch.Tensor = torch.stack(mc_outputs, dim=0)  # (N, B, 1)
            
            # Compute mean and variance
            uncertainty_mean: torch.Tensor = mc_stack.mean(dim=0)  # (B, 1)
            uncertainty_var: torch.Tensor = mc_stack.var(dim=0)    # (B, 1)
            uncertainty_std: torch.Tensor = torch.sqrt(uncertainty_var + 1e-10)
        else:
            # Single forward pass at test time
            uncertainty_mean = self.uncertainty_net(latent_agg)
            uncertainty_std = uncertainty_mean * 0.5  # Approximate
            mc_stack = uncertainty_mean.unsqueeze(0)
        
        # Inject uncertainty into scores
        base_scores_flat = base_scores.view(-1, 1) if base_scores.dim() == 1 else base_scores
        calibrated_scores: torch.Tensor = (
            base_scores_flat + self.uncertainty_scale * uncertainty_std
        )
        
        # Clamp to valid probability range
        calibrated_scores = torch.clamp(calibrated_scores, 0.0, 1.0)
        
        return {
            'calibrated_scores': calibrated_scores,
            'uncertainty_mean': uncertainty_mean,
            'uncertainty_std': uncertainty_std,
            'mc_samples': mc_stack if training else None
        }
    
    def compute_aleatoric_uncertainty(
        self, 
        latent: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute aleatoric (data) uncertainty separate from epistemic.
        
        Aleatoric uncertainty captures noise inherent in the data,
        while epistemic captures model uncertainty.
        
        Args:
            latent: Input tensor.
        
        Returns:
            Aleatoric uncertainty estimates.
        """
        if latent.dim() == 3:
            latent_agg = latent.mean(dim=1)
        else:
            latent_agg = latent
        
        # Simple MLP for aleatoric estimation
        aleatoric = self.uncertainty_net(latent_agg)
        return aleatoric


class CombinedRouterOutput(nn.Module):
    """
    Combines router weights with expert outputs and uncertainty.
    
    Final stage of the routing pipeline that:
    1. Takes sparse expert weights from memory router
    2. Aggregates expert predictions
    3. Applies uncertainty calibration
    4. Produces final anomaly score
    """
    
    def __init__(
        self,
        num_experts: int,
        uncertainty_scale: float = 0.3,
        use_weighted_average: bool = True
    ) -> None:
        """
        Initialize combined router output.
        
        Args:
            num_experts: Number of experts in MoA.
            uncertainty_scale: Scale factor for uncertainty injection.
            use_weighted_average: If True, use weighted avg; else use top-k only.
        """
        super().__init__()
        
        self.num_experts: int = num_experts
        self.use_weighted_average: bool = use_weighted_average
        
        # Uncertainty gate
        self.uncertainty_gate = UncertaintyAwareGate(
            input_dim=num_experts,  # Expert scores as input
            uncertainty_scale=uncertainty_scale
        )
    
    def forward(
        self,
        expert_scores: torch.Tensor,
        router_weights: torch.Tensor,
        latent: torch.Tensor,
        training: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Combine expert scores with router weights and uncertainty.
        
        Args:
            expert_scores: Scores from all experts, shape (B, num_experts).
            router_weights: Sparse weights from router, shape (B, num_experts).
            latent: JEPA latents for uncertainty estimation.
            training: Whether in training mode.
        
        Returns:
            Dictionary containing:
                - final_score: Calibrated anomaly score (B, 1).
                - raw_score: Unweighted average of expert scores.
                - weighted_score: Weighted combination.
                - uncertainty: Epistemic uncertainty estimate.
        """
        B, K = expert_scores.shape
        
        # Method 1: Weighted average using router weights
        if self.use_weighted_average:
            weighted_score: torch.Tensor = (
                expert_scores * router_weights
            ).sum(dim=-1, keepdim=True)  # (B, 1)
        else:
            # Method 2: Simple average of top-k experts
            top_values, _ = torch.topk(
                expert_scores * router_weights, 
                k=min(2, K), 
                dim=-1
            )
            weighted_score = top_values.mean(dim=-1, keepdim=True)
        
        # Raw average (baseline)
        raw_score: torch.Tensor = expert_scores.mean(dim=-1, keepdim=True)
        
        # Apply uncertainty calibration
        unc_output = self.uncertainty_gate.forward(
            latent=latent,
            base_scores=weighted_score,
            training=training
        )
        
        return {
            'final_score': unc_output['calibrated_scores'],
            'raw_score': raw_score,
            'weighted_score': weighted_score,
            'uncertainty_mean': unc_output['uncertainty_mean'],
            'uncertainty_std': unc_output['uncertainty_std'],
            'router_weights': router_weights
        }


if __name__ == '__main__':
    # Test Hierarchical Memory Router
    print("Hierarchical Memory Router Module")
    print("=" * 60)
    
    # Create dummy input
    B, T, d = 8, 50, 128
    latent = torch.randn(B, T, d)
    
    # Initialize router
    router = HierarchicalMemoryRouter(
        input_dim=d,
        hidden_dim=64,
        num_experts=4,
        top_k=2,
        gumbel_temperature=1.0
    )
    
    # Forward pass
    output = router(latent, hard_selection=False)
    
    print(f"Input shape: {latent.shape}")
    print(f"Expert weights shape: {output['weights'].shape}")
    print(f"Selected experts shape: {output['selected_experts'].shape}")
    print(f"Memory state shape: {output['memory_state'].shape}")
    print(f"Entropy (mean): {output['entropy'].mean().item():.4f}")
    
    # Test uncertainty gate
    print("\n" + "-" * 40)
    print("Testing Uncertainty-Aware Gate:")
    
    expert_scores = torch.rand(B, 4)
    combined = CombinedRouterOutput(num_experts=4, uncertainty_scale=0.3)
    
    final_output = combined(
        expert_scores=expert_scores,
        router_weights=output['weights'],
        latent=latent,
        training=True
    )
    
    print(f"Final score shape: {final_output['final_score'].shape}")
    print(f"Uncertainty (mean): {final_output['uncertainty_mean'].mean().item():.4f}")
    
    print("\n" + "=" * 60)
