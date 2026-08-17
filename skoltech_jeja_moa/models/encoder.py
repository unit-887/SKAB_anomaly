"""
CHARM-JEPA Encoder: Channel-Aware Representation Modeling with EMA Target.

This module implements the Shared Foundation encoder for the Memory-Augmented
JEPA-MoA architecture. It maps multi-channel SKAB sensor data into a shared
latent space using Joint Embedding Predictive Architecture principles.

Key Components:
    1. Channel-Aware Representation Modeling:
       - Independent temporal position embeddings
       - Channel identity embeddings for sensor-specific processing
    
    2. EMA Target Network:
       - θ_target ← τ * θ_target + (1-τ) * θ_online
       - Prevents representation collapse through momentum updates
    
    3. Block Masking:
       - Randomly masks contiguous time blocks in the input
       - Forces model to learn robust temporal dependencies
       - Prevents trivial solutions and representation collapse

Mathematical Formulation:
    Input: X ∈ ℝ^(B×T×C) [batch, time, channels]
    
    Position Embedding: PE(t) ∈ ℝ^d for t ∈ {0, ..., T-1}
    Channel Embedding: CE(c) ∈ ℝ^d for c ∈ {1, ..., C}
    
    Encoded: Z = Encoder(X ⊙ (1-M) + PE + CE)
    Target: Z_target = Target_Network(X)  # EMA updated
    
    Loss: L = ||Z - stop_grad(Z_target)||²
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import math


class ChannelAwarePositionEmbedding(nn.Module):
    """
    Channel-Aware Position Embedding for multi-channel time-series.
    
    Combines temporal position embeddings with channel identity embeddings
    to enable the model to distinguish between different sensors and their
    temporal positions.
    
    Mathematical Formulation:
        E(t, c) = PE(t) + CE(c)
        
        where:
            PE(t) = sinusoidal or learned embedding for time step t
            CE(c) = learned embedding for channel/sensor c
    
    Input Shape: (B, T, C)
    Output Shape: (B, T, C, d) or broadcasted to match encoder input
    """
    
    def __init__(
        self,
        embed_dim: int,
        max_time_steps: int = 512,
        num_channels: int = 10,
        embedding_type: str = 'learned',
        dropout: float = 0.1
    ) -> None:
        """
        Initialize channel-aware position embeddings.
        
        Args:
            embed_dim: Dimension of the embedding space (d).
            max_time_steps: Maximum sequence length for position embeddings.
            num_channels: Number of input channels/sensors.
            embedding_type: Type of position embedding ('learned' or 'sinusoidal').
            dropout: Dropout rate applied to embeddings.
        """
        super().__init__()
        
        self.embed_dim: int = embed_dim
        self.max_time_steps: int = max_time_steps
        self.num_channels: int = num_channels
        self.embedding_type: str = embedding_type
        
        # Temporal position embeddings
        if embedding_type == 'learned':
            self.temporal_embedding = nn.Embedding(max_time_steps, embed_dim)
        else:  # sinusoidal
            self.register_buffer(
                'temporal_embedding',
                self._make_sinusoidal_embedding(max_time_steps, embed_dim)
            )
        
        # Channel identity embeddings (learned)
        self.channel_embedding = nn.Embedding(num_channels, embed_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(p=dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _make_sinusoidal_embedding(
        self, 
        max_len: int, 
        d_model: int
    ) -> torch.Tensor:
        """
        Create sinusoidal position embeddings (Vaswani et al., 2017).
        
        Args:
            max_len: Maximum sequence length.
            d_model: Embedding dimension.
        
        Returns:
            Sinusoidal embedding tensor of shape (max_len, d_model).
        """
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe
    
    def _init_weights(self) -> None:
        """Initialize embedding weights."""
        if self.embedding_type == 'learned':
            nn.init.normal_(self.temporal_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.channel_embedding.weight, mean=0.0, std=0.02)
    
    def forward(
        self, 
        x: torch.Tensor, 
        channel_indices: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate channel-aware position embeddings.
        
        Args:
            x: Input tensor of shape (B, T, C) or (B, T, C, d_in).
            channel_indices: Optional explicit channel indices. If None,
                           uses default range [0, num_channels).
        
        Returns:
            Embeddings of shape (B, T, C, embed_dim) broadcasted for addition.
        """
        B, T, C = x.shape[:3]
        
        # Get temporal embeddings for sequence positions
        time_positions: torch.Tensor = torch.arange(0, T, device=x.device)
        temporal_emb: torch.Tensor = self.temporal_embedding(time_positions)  # (T, d)
        
        # Get channel embeddings
        if channel_indices is None:
            channel_indices = torch.arange(0, C, device=x.device)
        channel_emb: torch.Tensor = self.channel_embedding(channel_indices)  # (C, d)
        
        # Broadcast to (B, T, C, d) for element-wise addition
        # Reshape for broadcasting: temporal (1, T, 1, d), channel (1, 1, C, d)
        temporal_emb = temporal_emb.unsqueeze(0).unsqueeze(2)  # (1, T, 1, d)
        channel_emb = channel_emb.unsqueeze(0).unsqueeze(1)    # (1, 1, C, d)
        
        # Combine embeddings
        combined_emb: torch.Tensor = temporal_emb + channel_emb  # (1, T, C, d)
        
        # Apply dropout
        combined_emb = self.dropout(combined_emb)
        
        return combined_emb


class BlockMaskGenerator(nn.Module):
    """
    Block Mask Generator for JEPA-style masked modeling.
    
    Generates random contiguous block masks to prevent representation collapse
    and force the model to learn robust temporal dependencies.
    
    Mathematical Formulation:
        M ∈ {0, 1}^(B×T×C) where M[b, t, c] = 1 indicates masked position
        
        Block masking parameters:
            - num_blocks: Number of contiguous blocks to mask
            - min_block_size: Minimum block length in time
            - max_block_size: Maximum block length in time
            - mask_ratio: Expected proportion of masked elements
    
    Strategy:
        For each batch element and channel:
            1. Randomly select block start positions
            2. Randomly select block lengths within [min_block_size, max_block_size]
            3. Set mask values to 1 for blocked regions
"""
    
    def __init__(
        self,
        mask_ratio: float = 0.25,
        num_blocks: int = 2,
        min_block_size: int = 10,
        max_block_size: int = 30
    ) -> None:
        """
        Initialize block mask generator.
        
        Args:
            mask_ratio: Target proportion of masked elements (0 to 1).
            num_blocks: Number of contiguous blocks to generate per sample.
            min_block_size: Minimum block length in time steps.
            max_block_size: Maximum block length in time steps.
        """
        super().__init__()
        
        self.mask_ratio: float = mask_ratio
        self.num_blocks: int = num_blocks
        self.min_block_size: int = min_block_size
        self.max_block_size: int = max_block_size
    
    def forward(
        self, 
        x: torch.Tensor, 
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate block masks for input tensor.
        
        Args:
            x: Input tensor of shape (B, T, C) or (B, C, T).
            training: Whether in training mode (apply masks) or eval (no masks).
        
        Returns:
            Tuple of:
                - masked_x: Input with masked regions zeroed out.
                - mask: Binary mask tensor of same shape as x.
        """
        B, T, C = x.shape[0], x.shape[-2], x.shape[-1]
        device: torch.device = x.device
        
        # Initialize mask as zeros (no masking)
        mask: torch.Tensor = torch.zeros_like(x, dtype=torch.float32)
        
        if not training:
            return x, mask
        
        # Generate block masks for each batch element
        for b in range(B):
            for c in range(C):
                # Generate random blocks for this channel
                for _ in range(self.num_blocks):
                    # Random block size
                    block_size: int = torch.randint(
                        self.min_block_size, 
                        min(self.max_block_size + 1, T),
                        (1,)
                    ).item()
                    
                    # Random start position (ensure block fits)
                    max_start: int = max(0, T - block_size)
                    start_pos: int = torch.randint(0, max_start + 1, (1,)).item()
                    
                    # Apply mask to block region
                    mask[b, start_pos:start_pos + block_size, c] = 1.0
        
        # Apply mask to input
        masked_x: torch.Tensor = x * (1.0 - mask)
        
        return masked_x, mask


class CHARMJEPAAEncoder(nn.Module):
    """
    CHARM-JEPA Encoder: Channel-Aware Representation Modeling with JEPA.
    
    This is the online encoder network that processes masked inputs and
    produces latent representations. Uses a transformer-based architecture
    for capturing long-range temporal dependencies across channels.
    
    Architecture:
        Input: (B, T, C) → Channel-Aware Embedding → Transformer Blocks → (B, T, d)
    
    Attributes:
        embed_dim: Latent embedding dimension (d).
        num_heads: Number of attention heads.
        num_layers: Number of transformer encoder layers.
    """
    
    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        max_time_steps: int = 512,
        activation: str = 'gelu'
    ) -> None:
        """
        Initialize CHARM-JEPA encoder.
        
        Args:
            input_dim: Number of input channels (C).
            embed_dim: Latent embedding dimension (d).
            num_heads: Number of multi-head attention heads.
            num_layers: Number of transformer encoder layers.
            ff_dim: Feed-forward network hidden dimension.
            dropout: Dropout rate.
            max_time_steps: Maximum sequence length.
            activation: Activation function ('gelu' or 'relu').
        """
        super().__init__()
        
        self.input_dim: int = input_dim
        self.embed_dim: int = embed_dim
        
        # Input projection: (B, T, C) → (B, T, embed_dim)
        self.input_projection = nn.Linear(input_dim, embed_dim)
        
        # Channel-aware position embeddings
        self.pos_embedding = ChannelAwarePositionEmbedding(
            embed_dim=embed_dim,
            max_time_steps=max_time_steps,
            num_channels=input_dim,
            embedding_type='learned',
            dropout=dropout
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(embed_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize transformer weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode input time-series into latent representations.
        
        Args:
            x: Input tensor of shape (B, T, C).
            mask: Optional block mask of shape (B, T, C). If provided,
                 applies masking before encoding.
            return_attention: Whether to return attention weights.
        
        Returns:
            Tuple of:
                - latent: Encoded representations of shape (B, T, embed_dim).
                - attention_weights: Optional attention map of shape (B, h, T, T).
        """
        B, T, C = x.shape
        
        # Apply block masking if provided
        if mask is not None:
            x = x * (1.0 - mask)
        
        # Project to embedding dimension
        x = self.input_projection(x)  # (B, T, embed_dim)
        
        # Add channel-aware position embeddings
        pos_emb = self.pos_embedding(x)  # (1, T, C, embed_dim)
        # Sum over channel dimension after broadcasting
        pos_emb = pos_emb.sum(dim=2)  # (1, T, embed_dim)
        x = x + pos_emb  # (B, T, embed_dim)
        
        # Pass through transformer encoder
        if return_attention:
            attn_weights_list = []
            for layer in self.transformer_encoder.layers:
                x = layer(x)
                # Extract attention weights (implementation-dependent)
            attention_weights = None  # Simplified for now
        else:
            x = self.transformer_encoder(x)
            attention_weights = None
        
        # Apply layer normalization
        x = self.norm(x)  # (B, T, embed_dim)
        
        return x, attention_weights


class EMATargetNetwork(nn.Module):
    """
    EMA (Exponential Moving Average) Target Network for JEPA.
    
    Maintains a slowly-updated copy of the online encoder to provide
    stable targets for representation learning, preventing collapse.
    
    Update Rule:
        θ_target ← τ * θ_target + (1 - τ) * θ_online
        
        where τ (tau) is typically close to 1 (e.g., 0.996)
    
    This is inspired by BYOL, DINO, and MAE approaches.
    """
    
    def __init__(
        self, 
        online_encoder: CHARMJEPAAEncoder,
        ema_decay: float = 0.996
    ) -> None:
        """
        Initialize EMA target network.
        
        Args:
            online_encoder: The online encoder to track.
            ema_decay: EMA decay factor (τ). Higher values = slower updates.
        """
        super().__init__()
        
        self.online_encoder = online_encoder
        self.ema_decay: float = ema_decay
        
        # Create target network as a copy of online encoder
        self.target_encoder = self._create_target_network()
        
        # Initialize target weights as copy of online weights
        self._initialize_target_weights()
    
    def _create_target_network(self) -> CHARMJEPAAEncoder:
        """Create a fresh copy of the online encoder architecture."""
        return CHARMJEPAAEncoder(
            input_dim=self.online_encoder.input_dim,
            embed_dim=self.online_encoder.embed_dim,
            num_heads=len(self.online_encoder.transformer_encoder.layers[0].multihead_attn.in_proj_weight) // self.online_encoder.embed_dim if len(self.online_encoder.transformer_encoder.layers) > 0 else 8,
            num_layers=len(self.online_encoder.transformer_encoder.layers),
            ff_dim=self.online_encoder.transformer_encoder.layers[0].linear1.out_features if len(self.online_encoder.transformer_encoder.layers) > 0 else 1024,
            dropout=self.online_encoder.pos_embedding.dropout.p,
            max_time_steps=self.online_encoder.pos_embedding.max_time_steps
        )
    
    def _initialize_target_weights(self) -> None:
        """Copy online encoder weights to target encoder."""
        self._update_target_weights(decay=0.0)  # Full copy initially
    
    @torch.no_grad()
    def _update_target_weights(self, decay: Optional[float] = None) -> None:
        """
        Update target network weights using EMA rule.
        
        Args:
            decay: Override decay factor. If None, uses self.ema_decay.
        """
        if decay is None:
            decay = self.ema_decay
        
        # EMA update: θ_target = τ * θ_target + (1-τ) * θ_online
        for target_param, online_param in zip(
            self.target_encoder.parameters(),
            self.online_encoder.parameters()
        ):
            target_param.mul_(decay)
            target_param.add_(online_param, alpha=1.0 - decay)
    
    @torch.no_grad()
    def step(self) -> None:
        """Perform one EMA update step."""
        self._update_target_weights()
    
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Encode input using target network (no gradients).
        
        Args:
            x: Input tensor of shape (B, T, C).
            mask: Optional block mask.
        
        Returns:
            Target latent representations of shape (B, T, embed_dim).
        """
        latent, _ = self.target_encoder(x, mask=mask)
        return latent


class CHARMJEPAModule(nn.Module):
    """
    Complete CHARM-JEPA Module combining online encoder and EMA target.
    
    Implements the full JEPA training objective with block masking and
    EMA target network for representation learning on multi-channel
    time-series data.
    
    Loss Function:
        L_JEPA = ||Z_online - stop_grad(Z_target)||²
        
        where:
            Z_online = Encoder(masked_input)
            Z_target = Target_Network(full_input)
    """
    
    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ema_decay: float = 0.996,
        mask_ratio: float = 0.25,
        **kwargs: Any
    ) -> None:
        """
        Initialize CHARM-JEPA module.
        
        Args:
            input_dim: Number of input channels.
            embed_dim: Latent embedding dimension.
            num_heads: Number of attention heads.
            num_layers: Number of transformer layers.
            ema_decay: EMA decay factor for target network.
            mask_ratio: Proportion of input to mask.
            **kwargs: Additional arguments passed to encoder.
        """
        super().__init__()
        
        # Create online encoder
        self.online_encoder = CHARMJEPAAEncoder(
            input_dim=input_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            **kwargs
        )
        
        # Create EMA target network
        self.target_network = EMATargetNetwork(
            online_encoder=self.online_encoder,
            ema_decay=ema_decay
        )
        
        # Block mask generator
        self.mask_generator = BlockMaskGenerator(
            mask_ratio=mask_ratio,
            num_blocks=2,
            min_block_size=10,
            max_block_size=30
        )
        
        # Prediction head for JEPA (optional, for reconstruction)
        self.prediction_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, input_dim)  # Reconstruct original input
        )
    
    def forward(
        self, 
        x: torch.Tensor, 
        training: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through CHARM-JEPA module.
        
        Args:
            x: Input tensor of shape (B, T, C).
            training: Whether in training mode.
        
        Returns:
            Dictionary containing:
                - latent_online: Online encoder output (B, T, embed_dim).
                - latent_target: Target network output (B, T, embed_dim).
                - reconstructed: Reconstructed input (B, T, C).
                - mask: Applied block mask (B, T, C).
                - loss: JEPA loss value (scalar).
        """
        B, T, C = x.shape
        
        # Generate block masks (only in training)
        if training:
            masked_x, mask = self.mask_generator(x, training=True)
        else:
            masked_x, mask = x, torch.zeros_like(x)
        
        # Online encoder path (with masking)
        latent_online, _ = self.online_encoder(masked_x, mask=None)
        
        # Target encoder path (no masking, no gradients)
        with torch.no_grad():
            latent_target = self.target_network(x, mask=None)
        
        # Reconstruction head
        reconstructed = self.prediction_head(latent_online)
        
        # Compute JEPA loss: MSE between online and target latents
        if training:
            # Stop gradient on target
            target_detached = latent_target.detach()
            loss = F.mse_loss(latent_online, target_detached)
            
            # Add reconstruction loss for auxiliary supervision
            recon_loss = F.mse_loss(reconstructed, x)
            total_loss = loss + 0.1 * recon_loss  # Weight auxiliary loss
        else:
            loss = torch.tensor(0.0, device=x.device)
            total_loss = loss
        
        return {
            'latent_online': latent_online,
            'latent_target': latent_target,
            'reconstructed': reconstructed,
            'mask': mask,
            'loss': total_loss,
            'jepe_loss': loss
        }
    
    @torch.no_grad()
    def update_ema(self) -> None:
        """Update EMA target network weights."""
        self.target_network.step()
    
    def get_latent_dim(self) -> int:
        """Return the latent embedding dimension."""
        return self.online_encoder.embed_dim


if __name__ == '__main__':
    # Test CHARM-JEPA module
    print("CHARM-JEPA Encoder Module")
    print("=" * 60)
    
    # Create dummy input: batch=4, time=100, channels=6
    x = torch.randn(4, 100, 6)
    
    # Initialize module
    model = CHARMJEPAModule(
        input_dim=6,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        ema_decay=0.996,
        mask_ratio=0.25
    )
    
    # Forward pass
    outputs = model(x, training=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Latent online shape: {outputs['latent_online'].shape}")
    print(f"Latent target shape: {outputs['latent_target'].shape}")
    print(f"Reconstructed shape: {outputs['reconstructed'].shape}")
    print(f"Loss: {outputs['loss'].item():.4f}")
    print("\n" + "=" * 60)
