"""
Full System Integration: Memory-Augmented JEPA-MoA for Anomaly Detection.

This module combines all architectural components into a unified system:
    1. CHARM-JEPA Encoder (frozen after Phase 1)
    2. Mixture of Agents (MoA) Specialists
    3. Hard Example Mining (HEM) for expert training
    4. Hierarchical Memory Router with Uncertainty

The system follows a 4-phase training pipeline as specified in the blueprint.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from models.encoder import CHARMJEPAModule, CHARMJEPAAEncoder
from models.experts import MixtureOfAgents, SpecialistLSTMHead
from models.router import HierarchicalMemoryRouter, CombinedRouterOutput
from models.hem_loss import HardExampleMiningLoss


class MemoryAugmentedJEPAMoA(nn.Module):
    """
    Complete Memory-Augmented JEPA-MoA System.
    
    Integrates all components:
        JEPA Encoder → Latent Space → Router → Expert Selection → Final Score
    
    Attributes:
        encoder: CHARM-JEPA encoder (frozen during MoA training).
        moa: Mixture of Agents specialist network.
        router: Hierarchical memory router with Gumbel-Softmax.
        output_combiner: Combines expert outputs with uncertainty.
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 256,
        num_experts: int = 4,
        expert_hidden_dim: int = 64,
        router_hidden_dim: int = 128,
        router_top_k: int = 2,
        hem_percentile: float = 20.0,
        uncertainty_scale: float = 0.3,
        **encoder_kwargs: Any
    ) -> None:
        """
        Initialize complete system.
        
        Args:
            input_dim: Number of input channels (sensors).
            latent_dim: JEPA latent embedding dimension.
            num_experts: Number of specialist networks.
            expert_hidden_dim: LSTM hidden dim for each expert.
            router_hidden_dim: GRU hidden dim for router.
            router_top_k: Number of experts to select (sparse routing).
            hem_percentile: HEM percentile for expert training.
            uncertainty_scale: Scale factor for uncertainty injection.
            **encoder_kwargs: Additional arguments for JEPA encoder.
        """
        super().__init__()
        
        self.input_dim: int = input_dim
        self.latent_dim: int = latent_dim
        self.num_experts: int = num_experts
        
        # Phase 1: CHARM-JEPA Encoder
        self.encoder = CHARMJEPAModule(
            input_dim=input_dim,
            embed_dim=latent_dim,
            **encoder_kwargs
        )
        
        # Phase 2: Mixture of Agents
        self.moa = MixtureOfAgents(
            num_experts=num_experts,
            input_dim=latent_dim,
            hidden_dim=expert_hidden_dim
        )
        
        # Phase 3: Hierarchical Memory Router
        self.router = HierarchicalMemoryRouter(
            input_dim=latent_dim,
            hidden_dim=router_hidden_dim,
            num_experts=num_experts,
            top_k=router_top_k
        )
        
        # Phase 4: Output Combination with Uncertainty
        self.output_combiner = CombinedRouterOutput(
            num_experts=num_experts,
            uncertainty_scale=uncertainty_scale
        )
        
        # HEM Loss for expert training
        self.hem_loss = HardExampleMiningLoss(percentile=hem_percentile)
        
        # Track training phase
        self.current_phase: str = 'phase1_encoder'
    
    def set_phase(self, phase: str) -> None:
        """
        Set training phase and configure model accordingly.
        
        Phases:
            - phase1_encoder: Train JEPA encoder only
            - phase2_experts: Freeze encoder, train experts with HEM
            - phase3_router: Freeze encoder+experts, train router
            - phase4_full: Fine-tune entire system (optional)
        
        Args:
            phase: Phase identifier string.
        """
        self.current_phase = phase
        
        if phase == 'phase1_encoder':
            # Train encoder only
            self.encoder.train()
            for param in self.encoder.parameters():
                param.requires_grad = True
            
            self.moa.freeze_all_experts()
            self.router.eval()
            for param in self.router.parameters():
                param.requires_grad = False
            
        elif phase == 'phase2_experts':
            # Freeze encoder, train experts
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
            
            self.moa.unfreeze_all_experts()
            self.router.eval()
            for param in self.router.parameters():
                param.requires_grad = False
            
        elif phase == 'phase3_router':
            # Freeze encoder+experts, train router
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
            
            self.moa.freeze_all_experts()
            
            self.router.train()
            for name, param in self.router.named_parameters():
                param.requires_grad = True
            
        elif phase == 'phase4_full':
            # Unfreeze everything for fine-tuning
            self.encoder.train()
            for param in self.encoder.parameters():
                param.requires_grad = True
            
            self.moa.unfreeze_all_experts()
            self.router.train()
            for param in self.router.parameters():
                param.requires_grad = True
    
    def forward(
        self, 
        x: torch.Tensor,
        training: bool = True,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass through the system.
        
        Args:
            x: Input tensor of shape (B, T, C).
            training: Whether in training mode.
            return_intermediates: If True, return all intermediate outputs.
        
        Returns:
            Dictionary containing anomaly scores and optionally intermediates.
        """
        B, T, C = x.shape
        
        # Phase 1: JEPA Encoding
        encoder_output = self.encoder(x, training=training)
        latent = encoder_output['latent_online']  # (B, T, latent_dim)
        
        # Phase 2: Expert Processing
        expert_output = self.moa(latent)
        expert_scores = expert_output['all_scores']  # (B, num_experts)
        
        # Phase 3: Routing
        router_output = self.router(latent)
        router_weights = router_output['weights']  # (B, num_experts)
        
        # Phase 4: Combine with Uncertainty
        final_output = self.output_combiner(
            expert_scores=expert_scores,
            router_weights=router_weights,
            latent=latent,
            training=training
        )
        
        result: Dict[str, torch.Tensor] = {
            'anomaly_score': final_output['final_score'].squeeze(-1),  # (B,)
            'expert_scores': expert_scores,
            'router_weights': router_weights,
            'uncertainty': final_output['uncertainty_std'].squeeze(-1),
            'latent': latent if return_intermediates else None,
            'encoder_loss': encoder_output['loss'] if training else None
        }
        
        if return_intermediates:
            result.update({
                'selected_experts': router_output.get('selected_experts'),
                'router_entropy': router_output.get('entropy'),
                'gate_logits': router_output.get('gate_logits')
            })
        
        return result
    
    @torch.no_grad()
    def compute_anomaly_scores(
        self, 
        x: torch.Tensor,
        threshold: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute anomaly scores for inference (eval mode).
        
        Args:
            x: Input tensor of shape (B, T, C).
            threshold: Optional threshold for binary predictions.
        
        Returns:
            Dictionary with scores and optional predictions.
        """
        self.eval()
        output = self.forward(x, training=False)
        
        result = {
            'scores': output['anomaly_score'],
            'uncertainty': output['uncertainty'],
            'expert_scores': output['expert_scores'],
            'router_weights': output['router_weights']
        }
        
        if threshold is not None:
            result['predictions'] = (output['anomaly_score'] > threshold).float()
        
        return result
    
    def get_num_parameters(self) -> Dict[str, int]:
        """Count parameters in each component."""
        return {
            'encoder': sum(p.numel() for p in self.encoder.parameters()),
            'moa': sum(p.numel() for p in self.moa.parameters()),
            'router': sum(p.numel() for p in self.router.parameters()),
            'total': sum(p.numel() for p in self.parameters())
        }


class FullSystemTrainer:
    """
    Training orchestrator for the 4-phase pipeline.
    
    Manages the complete training workflow:
        Phase 1: Pre-train JEPA encoder with reconstruction loss
        Phase 2: Train MoA specialists with HEM on frozen latents
        Phase 3: Train router with sparse expert selection
        Phase 4: Optional end-to-end fine-tuning
    """
    
    def __init__(
        self,
        model: MemoryAugmentedJEPAMoA,
        device: torch.device,
        encoder_lr: float = 1e-4,
        expert_lr: float = 1e-3,
        router_lr: float = 1e-3,
        weight_decay: float = 1e-4
    ) -> None:
        """
        Initialize trainer.
        
        Args:
            model: The full system model.
            device: Training device (cuda/cpu/mps).
            encoder_lr: Learning rate for encoder phase.
            expert_lr: Learning rate for expert training.
            router_lr: Learning rate for router training.
            weight_decay: L2 regularization strength.
        """
        self.model = model.to(device)
        self.device = device
        
        # Separate optimizers for each phase
        self.encoder_optimizer = torch.optim.AdamW(
            model.encoder.parameters(),
            lr=encoder_lr,
            weight_decay=weight_decay
        )
        
        self.expert_optimizer = torch.optim.AdamW(
            model.moa.parameters(),
            lr=expert_lr,
            weight_decay=weight_decay
        )
        
        self.router_optimizer = torch.optim.AdamW(
            model.router.parameters(),
            lr=router_lr,
            weight_decay=weight_decay
        )
        
        # Schedulers
        self.encoder_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.encoder_optimizer, T_max=100
        )
        self.expert_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.expert_optimizer, mode='min', factor=0.5, patience=5
        )
        self.router_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.router_optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Training metrics
        self.training_history: Dict[str, List[float]] = {
            'encoder_loss': [],
            'expert_loss': [],
            'router_loss': [],
            'val_f1': [],
            'val_auc': []
        }
    
    def train_phase1_encoder(
        self,
        dataloader: torch.utils.data.DataLoader,
        num_epochs: int = 50,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, List[float]]:
        """
        Phase 1: Train JEPA encoder with masked reconstruction.
        
        Args:
            dataloader: Training data loader.
            num_epochs: Number of training epochs.
            val_loader: Optional validation loader.
        
        Returns:
            Training history dictionary.
        """
        self.model.set_phase('phase1_encoder')
        history = {'loss': [], 'val_loss': []}
        
        for epoch in range(num_epochs):
            self.model.encoder.train()
            epoch_loss = 0.0
            num_batches = 0
            
            for batch in dataloader:
                if len(batch) >= 2:
                    x = batch[0].to(self.device)  # (B, C, T) or (B, T, C)
                    
                    # Ensure correct shape: (B, T, C)
                    if x.dim() == 3 and x.shape[1] < x.shape[2]:
                        x = x.permute(0, 2, 1)
                    
                    # Forward pass
                    self.encoder_optimizer.zero_grad()
                    output = self.model.encoder(x, training=True)
                    loss = output['loss']
                    
                    # Backward pass
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.encoder.parameters(), max_norm=1.0
                    )
                    self.encoder_optimizer.step()
                    
                    # EMA update
                    self.model.encoder.update_ema()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
            
            avg_loss = epoch_loss / max(num_batches, 1)
            history['loss'].append(avg_loss)
            self.encoder_scheduler.step()
            
            # Validation
            if val_loader is not None:
                val_loss = self._validate_encoder(val_loader)
                history['val_loss'].append(val_loss)
            
            if epoch % 10 == 0:
                print(f"Phase 1 Epoch {epoch}: Loss={avg_loss:.4f}")
        
        self.training_history['encoder_loss'] = history['loss']
        return history
    
    def _validate_encoder(
        self, 
        val_loader: torch.utils.data.DataLoader
    ) -> float:
        """Validate encoder on validation set."""
        self.model.encoder.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(self.device)
                if x.dim() == 3 and x.shape[1] < x.shape[2]:
                    x = x.permute(0, 2, 1)
                
                output = self.model.encoder(x, training=False)
                total_loss += output['loss'].item()
                num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def train_phase2_experts(
        self,
        latent_dataloader: torch.utils.data.DataLoader,
        num_epochs: int = 30,
        file_labels: Optional[Dict[str, int]] = None
    ) -> Dict[str, List[float]]:
        """
        Phase 2: Train MoA specialists with Hard Example Mining.
        
        Args:
            latent_dataloader: DataLoader providing pre-computed latents.
            num_epochs: Number of training epochs.
            file_labels: Mapping from file keys to expert assignments.
        
        Returns:
            Training history dictionary.
        """
        self.model.set_phase('phase2_experts')
        history = {'loss': [], 'hem_stats': []}
        
        for epoch in range(num_epochs):
            self.model.moa.train()
            epoch_loss = 0.0
            num_batches = 0
            
            for batch in latent_dataloader:
                latent = batch[0].to(self.device)  # (B, T, d)
                labels = batch[1].to(self.device)  # (B,) or (B, T)
                
                # Forward through experts
                expert_output = self.model.moa(latent)
                expert_scores = expert_output['all_scores']  # (B, K)
                
                # Aggregate to sequence-level if needed
                if labels.dim() == 2:
                    labels = (labels.mean(dim=1) > 0.5).float()
                
                # Apply HEM loss per expert
                total_hem_loss = 0.0
                for k in range(self.model.num_experts):
                    expert_k_scores = expert_scores[:, k:k+1]
                    hem_loss, _ = self.model.hem_loss(expert_k_scores, labels.unsqueeze(-1))
                    total_hem_loss += hem_loss
                
                # Backward pass
                self.expert_optimizer.zero_grad()
                (total_hem_loss / self.model.num_experts).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.moa.parameters(), max_norm=1.0
                )
                self.expert_optimizer.step()
                
                epoch_loss += total_hem_loss.item() / self.model.num_experts
                num_batches += 1
            
            avg_loss = epoch_loss / max(num_batches, 1)
            history['loss'].append(avg_loss)
            history['hem_stats'].append(self.model.hem_loss.get_stats())
            
            if epoch % 5 == 0:
                print(f"Phase 2 Epoch {epoch}: HEM Loss={avg_loss:.4f}")
        
        self.training_history['expert_loss'] = history['loss']
        return history
    
    def train_phase3_router(
        self,
        latent_dataloader: torch.utils.data.DataLoader,
        num_epochs: int = 20
    ) -> Dict[str, List[float]]:
        """
        Phase 3: Train router with expert combination.
        
        Args:
            latent_dataloader: DataLoader with latents and labels.
            num_epochs: Number of training epochs.
        
        Returns:
            Training history dictionary.
        """
        self.model.set_phase('phase3_router')
        history = {'loss': [], 'entropy': []}
        
        for epoch in range(num_epochs):
            self.model.router.train()
            epoch_loss = 0.0
            epoch_entropy = 0.0
            num_batches = 0
            
            for batch in latent_dataloader:
                latent = batch[0].to(self.device)
                labels = batch[1].to(self.device)
                
                if labels.dim() == 2:
                    labels = (labels.mean(dim=1) > 0.5).float()
                
                # Get expert scores (frozen)
                with torch.no_grad():
                    expert_output = self.model.moa(latent)
                    expert_scores = expert_output['all_scores']
                
                # Route and combine
                router_output = self.model.router(latent)
                router_weights = router_output['weights']
                
                final_output = self.model.output_combiner(
                    expert_scores=expert_scores,
                    router_weights=router_weights,
                    latent=latent,
                    training=True
                )
                
                # Binary cross-entropy on final score
                loss = F.binary_cross_entropy(
                    final_output['final_score'].squeeze(-1),
                    labels
                )
                
                # Add entropy regularization for exploration
                entropy_bonus = -router_output['entropy'].mean() * 0.01
                total_loss = loss + entropy_bonus
                
                # Backward pass
                self.router_optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.router.parameters(), max_norm=1.0
                )
                self.router_optimizer.step()
                
                # Anneal Gumbel temperature
                self.model.router.anneal_temperature()
                
                epoch_loss += loss.item()
                epoch_entropy += router_output['entropy'].mean().item()
                num_batches += 1
            
            avg_loss = epoch_loss / max(num_batches, 1)
            avg_entropy = epoch_entropy / max(num_batches, 1)
            history['loss'].append(avg_loss)
            history['entropy'].append(avg_entropy)
            
            if epoch % 5 == 0:
                print(f"Phase 3 Epoch {epoch}: Loss={avg_loss:.4f}, Entropy={avg_entropy:.4f}")
        
        self.training_history['router_loss'] = history['loss']
        return history
    
    def save_checkpoint(self, path: str, phase: str) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'phase': phase,
            'model_state_dict': self.model.state_dict(),
            'encoder_optimizer': self.encoder_optimizer.state_dict(),
            'expert_optimizer': self.expert_optimizer.state_dict(),
            'router_optimizer': self.router_optimizer.state_dict(),
            'training_history': self.training_history
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> str:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.encoder_optimizer.load_state_dict(checkpoint['encoder_optimizer'])
        self.expert_optimizer.load_state_dict(checkpoint['expert_optimizer'])
        self.router_optimizer.load_state_dict(checkpoint['router_optimizer'])
        self.training_history = checkpoint.get('training_history', self.training_history)
        
        phase = checkpoint.get('phase', 'unknown')
        print(f"Checkpoint loaded from {path} (Phase: {phase})")
        return phase


if __name__ == '__main__':
    # Test full system
    print("Memory-Augmented JEPA-MoA Full System")
    print("=" * 60)
    
    # Create dummy input
    B, T, C = 4, 100, 6
    x = torch.randn(B, T, C)
    
    # Initialize system
    model = MemoryAugmentedJEPAMoA(
        input_dim=C,
        latent_dim=128,
        num_experts=4,
        expert_hidden_dim=64,
        router_hidden_dim=64,
        router_top_k=2
    )
    
    # Print parameter counts
    param_counts = model.get_num_parameters()
    print(f"\nParameter Counts:")
    for key, count in param_counts.items():
        print(f"  {key}: {count:,}")
    
    # Forward pass
    output = model(x, training=True, return_intermediates=True)
    
    print(f"\nInput shape: {x.shape}")
    print(f"Anomaly score shape: {output['anomaly_score'].shape}")
    print(f"Expert scores shape: {output['expert_scores'].shape}")
    print(f"Router weights shape: {output['router_weights'].shape}")
    print(f"Uncertainty shape: {output['uncertainty'].shape}")
    
    print("\n" + "=" * 60)
