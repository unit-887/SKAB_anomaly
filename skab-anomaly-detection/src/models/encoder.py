"""CHARM-JEPA Encoder: 1D Temporal CNN with Channel Attention."""

from __future__ import annotations

import logging
import math
from typing import Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TemporalConvBlock(nn.Module):
    """
    1D Temporal Convolution Block with GroupNorm and GELU.
    
    Architecture:
        Conv1d(kernel=3, padding="same") -> GroupNorm -> GELU
    
    Attributes:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size (default 3).
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        num_groups: int = 8,
    ):
        """
        Initialize the temporal convolution block.
        
        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Convolution kernel size.
            num_groups: Number of groups for GroupNorm.
        """
        super().__init__()
        
        # Ensure padding keeps sequence length same
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        
        # GroupNorm: num_groups must divide num_channels
        num_groups = min(num_groups, out_channels)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.activation = nn.GELU()
        
        logger.debug(
            f"TemporalConvBlock: {in_channels} -> {out_channels}, "
            f"kernel={kernel_size}, groups={num_groups}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C_in, T).
        
        Returns:
            torch.Tensor: Output tensor of shape (B, C_out, T).
        """
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal sequences.
    
    Attributes:
        d_model: Dimension of the model (latent dimension).
        max_len: Maximum sequence length.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Dimension of the model.
            max_len: Maximum sequence length.
        """
        super().__init__()
        
        # Create position encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Compute sinusoidal frequencies
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer("pe", pe.unsqueeze(0))  # Shape: (1, max_len, d_model)
        
        logger.debug(f"SinusoidalPositionalEncoding: d_model={d_model}, max_len={max_len}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (B, T, d_model) or (B, d_model, T).
        
        Returns:
            torch.Tensor: Output with positional encoding added.
        """
        # Handle both (B, T, d) and (B, d, T) formats
        if x.dim() == 3:
            if x.size(1) == self.pe.size(2):  # (B, d, T) format
                x = x + self.pe[:, :, :x.size(2)].transpose(1, 2)
            else:  # (B, T, d) format
                x = x + self.pe[:, :x.size(1), :]
        return x


class ChannelAttention(nn.Module):
    """
    Learnable channel attention/embedding for sensor channels.
    
    This module creates learnable embeddings for each sensor channel
    and ADDS them to the encoded features.
    
    Attributes:
        num_channels: Number of sensor channels (8 for SKAB).
        embedding_dim: Dimension of channel embeddings.
    """
    
    def __init__(
        self, 
        num_channels: int = 8, 
        embedding_dim: int = 32,
        share_embedding: Optional[nn.Embedding] = None,
    ):
        """
        Initialize channel attention.
        
        Args:
            num_channels: Number of sensor channels.
            embedding_dim: Dimension of channel embeddings.
            share_embedding: Optional shared embedding layer to use.
        """
        super().__init__()
        
        self.num_channels = num_channels
        self.embedding_dim = embedding_dim
        
        # Use shared embedding or create new one
        if share_embedding is not None:
            self.channel_embedding = share_embedding
        else:
            self.channel_embedding = nn.Embedding(num_channels, embedding_dim)
        
        # Projection to match latent dimension
        self.projection = nn.Linear(embedding_dim, embedding_dim)
        
        logger.debug(
            f"ChannelAttention: {num_channels} channels, embedding_dim={embedding_dim}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add channel embeddings to input features.
        
        Args:
            x: Input tensor of shape (B, T, d) where d >= embedding_dim.
        
        Returns:
            torch.Tensor: Output with channel embeddings added.
        """
        B, T, d = x.shape
        
        # Create channel indices
        channel_indices = torch.arange(
            self.num_channels, device=x.device
        ).unsqueeze(0).expand(B * T, -1)  # (B*T, num_channels)
        
        # Get embeddings
        emb = self.channel_embedding(channel_indices)  # (B*T, num_channels, emb_dim)
        
        # Average across channels (simple fusion)
        emb = emb.mean(dim=1)  # (B*T, emb_dim)
        
        # Project to match input dimension
        emb = self.projection(emb)  # (B*T, emb_dim)
        
        # Reshape and add to input
        emb = emb.view(B, T, self.embedding_dim)
        
        # Pad or truncate to match d
        if emb.size(2) < d:
            emb = torch.cat([emb, torch.zeros(B, T, d - self.embedding_dim, device=x.device)], dim=-1)
        elif emb.size(2) > d:
            emb = emb[:, :, :d]
        
        return x + emb


class CHARMJPAEncoder(nn.Module):
    """
    CHARM-JEPA Encoder: 1D Temporal CNN with Channel Attention.
    
    Architecture:
        Input: X ∈ R^{B × T × F} (e.g., B × 64 × 8)
        → 4 TemporalConvBlock layers (Conv1d + GroupNorm + GELU)
        → 2 strided Conv1d layers for downsampling (64→32→16)
        → 1×1 Conv1d projection to latent_dim
        → Channel attention + Positional encoding
        Output: Z ∈ R^{B × L × d} (e.g., B × 16 × 64)
    
    CRITICAL: Uses strided convolutions for downsampling, NOT MaxPool1d.
    
    Attributes:
        num_channels: Number of input sensor channels (F=8).
        latent_dim: Latent dimension (d=64).
        latent_length: Latent sequence length (L=16).
        hidden_dim: Hidden dimension in conv blocks.
    """
    
    def __init__(
        self,
        num_channels: int = 8,
        latent_dim: int = 64,
        latent_length: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 4,
    ):
        """
        Initialize the CHARM-JEPA encoder.
        
        Args:
            num_channels: Number of input sensor channels.
            latent_dim: Latent feature dimension.
            latent_length: Latent sequence length.
            hidden_dim: Hidden dimension in convolution blocks.
            num_layers: Number of temporal conv layers.
        """
        super().__init__()
        
        self.num_channels = num_channels
        self.latent_dim = latent_dim
        self.latent_length = latent_length
        self.hidden_dim = hidden_dim
        
        # Expose channel_embedding directly for test access
        self.channel_embedding = nn.Embedding(num_channels, 32)
        
        logger.info(
            f"Initializing CHARMJPAEncoder: "
            f"input={num_channels}, latent={latent_dim}×{latent_length}"
        )
        
        # Initial projection from sensor channels to hidden_dim
        self.input_projection = nn.Conv1d(
            in_channels=num_channels,
            out_channels=hidden_dim,
            kernel_size=1,
            bias=False,
        )
        
        # Temporal convolution blocks
        self.conv_blocks = nn.ModuleList()
        for i in range(num_layers):
            in_ch = hidden_dim if i > 0 else hidden_dim
            out_ch = hidden_dim
            self.conv_blocks.append(TemporalConvBlock(in_ch, out_ch))
        
        # Downsampling with strided convolutions (NOT MaxPool)
        # 64 → 32 → 16
        self.downsample1 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            stride=2,  # Downsample by 2
            padding=1,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=hidden_dim)
        
        self.downsample2 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            stride=2,  # Downsample by 2 again
            padding=1,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=hidden_dim)
        
        # Final projection to latent_dim
        self.latent_projection = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=latent_dim,
            kernel_size=1,
            bias=False,
        )
        
        # Channel attention module (uses self.channel_embedding)
        self.channel_attention_module = ChannelAttention(
            num_channels=num_channels,
            embedding_dim=32,
            share_embedding=self.channel_embedding,
        )
        
        # Positional encoding
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=latent_dim,
            max_len=latent_length,
        )
        
        self.activation = nn.GELU()
        
        # Log architecture summary
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"CHARMJPAEncoder total parameters: {total_params:,}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input window to latent representation.
        
        Args:
            x: Input tensor of shape (B, T, F) where:
                B = batch size
                T = window length (e.g., 64)
                F = number of sensors (e.g., 8)
        
        Returns:
            torch.Tensor: Latent representation of shape (B, L, d) where:
                L = latent length (e.g., 16)
                d = latent dimension (e.g., 64)
        """
        B, T, F = x.shape
        
        # Convert to (B, F, T) for Conv1d
        x = x.transpose(1, 2)  # (B, F, T)
        
        # Initial projection
        x = self.input_projection(x)  # (B, hidden, T)
        
        # Temporal convolution blocks
        for block in self.conv_blocks:
            x = block(x)
        
        # Downsampling layer 1: 64 → 32
        x = self.downsample1(x)  # (B, hidden, T/2)
        x = self.norm1(x)
        x = self.activation(x)
        
        # Downsampling layer 2: 32 → 16
        x = self.downsample2(x)  # (B, hidden, T/4)
        x = self.norm2(x)
        x = self.activation(x)
        
        # Project to latent dimension
        x = self.latent_projection(x)  # (B, latent_dim, T/4)
        
        # Convert back to (B, T/4, latent_dim)
        x = x.transpose(1, 2)  # (B, L, d)
        
        # Apply channel attention using the shared embedding
        x = self.channel_attention_module(x)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        return x
    
    def get_output_shape(self, input_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """
        Get output shape given input shape.
        
        Args:
            input_shape: Input shape (B, T, F).
        
        Returns:
            Tuple[int, int, int]: Output shape (B, L, d).
        """
        B, T, F = input_shape
        L = T // 4  # Two downsampling layers with stride 2
        return (B, L, self.latent_dim)
