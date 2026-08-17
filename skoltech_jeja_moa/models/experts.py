"""
Mixture of Agents (MoA) Specialist Heads for Anomaly Detection.

This module implements a fleet of lightweight LSTM-based specialist networks
that sit on top of the frozen JEPA latent space. Each expert is trained on
a specific fault cluster or file type to develop specialized detection capabilities.

Key Design Principles:
    1. Lightweight Architecture: Small LSTM heads to prevent overfitting
    2. Specialization: Each expert focuses on one fault type/file
    3. Frozen Base: JEPA encoder remains frozen during expert training
    4. Parallel Execution: All experts can run in parallel for inference

Mathematical Formulation:
    Input: Z ∈ ℝ^(B×T×d) from frozen JEPA encoder
    
    For each expert k ∈ {1, ..., K}:
        h_t^k = LSTM^k(Z_t, h_{t-1}^k)
        y^k = MLP^k(h_T^k) ∈ ℝ^1 (anomaly score)
    
    Output: {y^1, y^2, ..., y^K} - one score per expert
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from models.encoder import CHARMJEPAModule


class SpecialistLSTMHead(nn.Module):
    """
    Lightweight LSTM-based specialist head for anomaly detection.
    
    Processes JEPA latent representations and produces anomaly scores
    for a specific fault type or operating condition.
    
    Architecture:
        Input: (B, T, d) → LSTM → Final Hidden State → MLP → Scalar Score
    
    Attributes:
        input_dim: Dimension of JEPA latent space (d).
        hidden_dim: LSTM hidden dimension.
        output_dim: Always 1 (anomaly score).
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False
    ) -> None:
        """
        Initialize specialist LSTM head.
        
        Args:
            input_dim: Dimension of input latent space from JEPA encoder.
            hidden_dim: LSTM hidden layer dimension.
            num_layers: Number of LSTM layers.
            dropout: Dropout rate between LSTM layers.
            bidirectional: Whether to use bidirectional LSTM.
        """
        super().__init__()
        
        self.input_dim: int = input_dim
        self.hidden_dim: int = hidden_dim
        self.num_layers: int = num_layers
        self.bidirectional: bool = bidirectional
        
        # LSTM for temporal processing
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional
        )
        
        # MLP head for scalar anomaly score
        mlp_input_dim: int = hidden_dim * 2 if bidirectional else hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output in [0, 1] as anomaly probability
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize LSTM and MLP weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
        
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(
        self, 
        latent: torch.Tensor,
        return_hidden: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Process JEPA latents and produce anomaly score.
        
        Args:
            latent: Input tensor of shape (B, T, d) from JEPA encoder.
            return_hidden: Whether to return final hidden state.
        
        Returns:
            Tuple of:
                - scores: Anomaly scores of shape (B, 1) in range [0, 1].
                - hidden_state: Final LSTM hidden state (optional).
        """
        B, T, d = latent.shape
        
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(latent)
        # lstm_out: (B, T, hidden_dim * num_directions)
        # h_n: (num_layers * num_directions, B, hidden_dim)
        
        # Use final hidden state (last layer, both directions if bidirectional)
        if self.bidirectional:
            # Concatenate forward and backward final states
            h_forward = h_n[-2, :, :]  # Last layer forward
            h_backward = h_n[-1, :, :]  # Last layer backward
            h_final = torch.cat([h_forward, h_backward], dim=-1)
        else:
            h_final = h_n[-1, :, :]  # Last layer final state
        
        # Pass through MLP for scalar score
        scores: torch.Tensor = self.mlp(h_final)  # (B, 1)
        
        if return_hidden:
            return scores, h_final
        else:
            return scores, None


class MixtureOfAgents(nn.Module):
    """
    Mixture of Agents (MoA): Fleet of specialist LSTM heads.
    
    Manages multiple specialist networks, each trained on different
    fault types or operating conditions. Provides unified interface
    for parallel execution and expert selection.
    
    Mathematical Formulation:
        Experts: E = {E_1, E_2, ..., E_K} where E_k is specialist k
        
        For input Z:
            Scores: S = [E_1(Z), E_2(Z), ..., E_K(Z)] ∈ ℝ^(B×K)
        
        During routing (with router weights W):
            Final Score: y = Σ_k W_k * E_k(Z)
    """
    
    def __init__(
        self,
        num_experts: int,
        input_dim: int,
        hidden_dim: int = 64,
        expert_configs: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Initialize Mixture of Agents.
        
        Args:
            num_experts: Total number of specialist networks (K).
            input_dim: Dimension of JEPA latent space.
            hidden_dim: Default LSTM hidden dimension for all experts.
            expert_configs: Optional list of per-expert configurations.
                          If None, all experts use default settings.
        """
        super().__init__()
        
        self.num_experts: int = num_experts
        self.input_dim: int = input_dim
        self.default_hidden_dim: int = hidden_dim
        
        # Create expert networks
        self.experts = nn.ModuleList()
        self.expert_names: List[str] = []
        
        for i in range(num_experts):
            # Get config for this expert (or use defaults)
            if expert_configs is not None and i < len(expert_configs):
                config: Dict[str, Any] = expert_configs[i]
                expert_hidden_dim: int = config.get('hidden_dim', hidden_dim)
                expert_num_layers: int = config.get('num_layers', 2)
                expert_dropout: float = config.get('dropout', 0.1)
                expert_bidirectional: bool = config.get('bidirectional', False)
                expert_name: str = config.get('name', f'expert_{i}')
            else:
                expert_hidden_dim = hidden_dim
                expert_num_layers = 2
                expert_dropout = 0.1
                expert_bidirectional = False
                expert_name = f'expert_{i}'
            
            # Create specialist head
            expert = SpecialistLSTMHead(
                input_dim=input_dim,
                hidden_dim=expert_hidden_dim,
                num_layers=expert_num_layers,
                dropout=expert_dropout,
                bidirectional=expert_bidirectional
            )
            
            self.experts.append(expert)
            self.expert_names.append(expert_name)
        
        # Expert metadata (set during training assignment)
        self.expert_fault_types: Dict[int, str] = {}
        self.expert_file_assignments: Dict[int, List[str]] = {}
    
    def assign_expert_to_fault(
        self, 
        expert_idx: int, 
        fault_type: str,
        file_keys: Optional[List[str]] = None
    ) -> None:
        """
        Assign an expert to a specific fault type.
        
        Args:
            expert_idx: Index of the expert (0 to num_experts-1).
            fault_type: String identifier for the fault type.
            file_keys: Optional list of file keys associated with this fault.
        """
        if expert_idx < 0 or expert_idx >= self.num_experts:
            raise ValueError(
                f"Expert index {expert_idx} out of range [0, {self.num_experts-1}]"
            )
        
        self.expert_fault_types[expert_idx] = fault_type
        if file_keys is not None:
            self.expert_file_assignments[expert_idx] = file_keys
    
    def forward(
        self, 
        latent: torch.Tensor,
        expert_indices: Optional[List[int]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all (or selected) experts.
        
        Args:
            latent: Input tensor of shape (B, T, d) from JEPA encoder.
            expert_indices: Optional list of expert indices to run.
                           If None, runs all experts.
        
        Returns:
            Dictionary containing:
                - all_scores: Tensor of shape (B, K) with all expert scores.
                - expert_outputs: Dict mapping expert_idx to (scores, hidden).
        """
        B, T, d = latent.shape
        
        # Determine which experts to run
        if expert_indices is None:
            expert_indices = list(range(self.num_experts))
        
        # Run selected experts
        expert_outputs: Dict[int, Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
        all_scores_list: List[torch.Tensor] = []
        
        for idx in expert_indices:
            if idx < 0 or idx >= self.num_experts:
                raise ValueError(f"Expert index {idx} out of range")
            
            expert = self.experts[idx]
            scores, hidden = expert(latent, return_hidden=True)
            
            expert_outputs[idx] = (scores, hidden)
            all_scores_list.append(scores)
        
        # Stack all scores: (B, K)
        all_scores: torch.Tensor = torch.cat(all_scores_list, dim=-1)
        
        return {
            'all_scores': all_scores,  # (B, K)
            'expert_outputs': expert_outputs
        }
    
    def get_expert_score(
        self, 
        latent: torch.Tensor, 
        expert_idx: int
    ) -> torch.Tensor:
        """
        Get anomaly score from a single expert.
        
        Args:
            latent: Input tensor of shape (B, T, d).
            expert_idx: Index of the expert to query.
        
        Returns:
            Anomaly scores of shape (B, 1).
        """
        scores, _ = self.experts[expert_idx](latent)
        return scores
    
    def get_expert_metadata(self, expert_idx: int) -> Dict[str, Any]:
        """
        Retrieve metadata for a specific expert.
        
        Args:
            expert_idx: Index of the expert.
        
        Returns:
            Dictionary with fault_type, file_keys, and other metadata.
        """
        if expert_idx < 0 or expert_idx >= self.num_experts:
            raise ValueError(f"Expert index {expert_idx} out of range")
        
        return {
            'expert_idx': expert_idx,
            'expert_name': self.expert_names[expert_idx],
            'fault_type': self.expert_fault_types.get(expert_idx, 'unassigned'),
            'file_keys': self.expert_file_assignments.get(expert_idx, [])
        }
    
    def freeze_all_experts(self) -> None:
        """Freeze parameters of all experts."""
        for expert in self.experts:
            expert.eval()
            for param in expert.parameters():
                param.requires_grad = False
    
    def unfreeze_all_experts(self) -> None:
        """Unfreeze parameters of all experts."""
        for expert in self.experts:
            expert.train()
            for param in expert.parameters():
                param.requires_grad = True
    
    def freeze_expert(self, expert_idx: int) -> None:
        """Freeze parameters of a specific expert."""
        expert = self.experts[expert_idx]
        expert.eval()
        for param in expert.parameters():
            param.requires_grad = False
    
    def unfreeze_expert(self, expert_idx: int) -> None:
        """Unfreeze parameters of a specific expert."""
        expert = self.experts[expert_idx]
        expert.train()
        for param in expert.parameters():
            param.requires_grad = True


class ExpertTrainer:
    """
    Training utility for individual MoA specialists.
    
    Handles the training loop for a single expert network with
    Hard Example Mining (HEM) support.
    """
    
    def __init__(
        self,
        expert: SpecialistLSTMHead,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4
    ) -> None:
        """
        Initialize expert trainer.
        
        Args:
            expert: The specialist LSTM head to train.
            device: Device to run training on.
            learning_rate: Learning rate for optimizer.
            weight_decay: L2 regularization strength.
        """
        self.expert: SpecialistLSTMHead = expert.to(device)
        self.device: torch.device = device
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            expert.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=False
        )
    
    def train_step(
        self, 
        latent: torch.Tensor, 
        labels: torch.Tensor
    ) -> float:
        """
        Perform one training step.
        
        Args:
            latent: Input tensor of shape (B, T, d).
            labels: Binary anomaly labels of shape (B,) or (B, T).
        
        Returns:
            Loss value for this step.
        """
        self.expert.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        scores, _ = self.expert(latent)  # (B, 1)
        
        # Ensure labels are correct shape
        if labels.dim() == 2:
            # Aggregate temporal labels to sequence-level
            labels = (labels.mean(dim=1) > 0.5).float()
        
        # Binary cross-entropy loss
        loss = F.binary_cross_entropy(scores.squeeze(-1), labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.expert.parameters(), max_norm=1.0)
        
        # Optimizer step
        self.optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def evaluate(
        self, 
        latent: torch.Tensor, 
        labels: torch.Tensor
    ) -> Tuple[float, torch.Tensor]:
        """
        Evaluate expert on validation data.
        
        Args:
            latent: Input tensor of shape (B, T, d).
            labels: Binary anomaly labels of shape (B,) or (B, T).
        
        Returns:
            Tuple of (loss, predictions).
        """
        self.expert.eval()
        
        # Forward pass
        scores, _ = self.expert(latent)
        
        # Ensure labels are correct shape
        if labels.dim() == 2:
            labels = (labels.mean(dim=1) > 0.5).float()
        
        # Compute loss
        loss = F.binary_cross_entropy(scores.squeeze(-1), labels)
        
        # Generate predictions
        predictions = (scores.squeeze(-1) > 0.5).float()
        
        return loss.item(), predictions


if __name__ == '__main__':
    # Test MoA module
    print("Mixture of Agents (MoA) Module")
    print("=" * 60)
    
    # Create dummy JEPA latents: batch=8, time=100, latent_dim=128
    latent = torch.randn(8, 100, 128)
    
    # Initialize MoA with 4 experts
    moa = MixtureOfAgents(
        num_experts=4,
        input_dim=128,
        hidden_dim=64
    )
    
    # Assign experts to fault types
    moa.assign_expert_to_fault(0, 'cavitation', ['file_01', 'file_02'])
    moa.assign_expert_to_fault(1, 'valve_problem', ['file_03', 'file_04'])
    moa.assign_expert_to_fault(2, 'leakage', ['file_05', 'file_06'])
    moa.assign_expert_to_fault(3, 'bearing_fault', ['file_07', 'file_08'])
    
    # Forward pass through all experts
    outputs = moa(latent)
    
    print(f"Input latent shape: {latent.shape}")
    print(f"All expert scores shape: {outputs['all_scores'].shape}")
    print(f"Number of experts: {moa.num_experts}")
    
    # Print expert metadata
    for i in range(moa.num_experts):
        meta = moa.get_expert_metadata(i)
        print(f"\nExpert {i}: {meta['expert_name']}")
        print(f"  Fault Type: {meta['fault_type']}")
        print(f"  Files: {meta['file_keys']}")
    
    print("\n" + "=" * 60)
