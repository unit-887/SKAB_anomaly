"""Hard Example Mining utilities for expert training.

Implements class-balanced Hard Example Mining (HEM) to focus training
on difficult samples while maintaining balanced representation across
fault types.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np

logger = logging.getLogger(__name__)


class HardExampleMiner:
    """Selects hard examples for training with class balancing.
    
    Hard Example Mining (HEM) focuses training on samples with high loss,
    which are typically misclassified or poorly modeled examples. This
    implementation adds class balancing to ensure fair representation
    across different fault types.
    
    Attributes:
        percentile: Fraction of hardest examples to select (0.0-1.0).
        warmup_epochs: Number of epochs to skip HEM (train on all data).
        min_samples: Minimum number of samples to select per batch.
        max_samples: Maximum number of samples to select per batch.
        current_epoch: Current training epoch.
        
    Example:
        >>> hem = HardExampleMiner(percentile=0.25, warmup_epochs=5)
        >>> losses = torch.tensor([0.1, 0.5, 0.9, 0.3, 0.8])
        >>> indices = hem.select_hard_examples(losses)
        >>> # Returns indices of top 25% highest losses
    """
    
    def __init__(
        self,
        percentile: float = 0.25,
        warmup_epochs: int = 5,
        min_samples: int = 8,
        max_samples: Optional[int] = None
    ) -> None:
        """Initialize Hard Example Miner.
        
        Args:
            percentile: Fraction of hardest examples to select (0.0-1.0).
                       Default 0.25 selects top 25% hardest.
            warmup_epochs: Number of initial epochs to skip HEM.
                          During warmup, all examples are used.
            min_samples: Minimum number of samples to select per batch.
                        Ensures stable gradients even with small batches.
            max_samples: Maximum number of samples to select. If None,
                        no upper limit is applied.
        """
        if not 0.0 < percentile <= 1.0:
            raise ValueError(f"Percentile must be in (0, 1], got {percentile}")
        if warmup_epochs < 0:
            raise ValueError(f"Warmup epochs must be non-negative, got {warmup_epochs}")
        if min_samples < 1:
            raise ValueError(f"Min samples must be >= 1, got {min_samples}")
        
        self.percentile = percentile
        self.warmup_epochs = warmup_epochs
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.current_epoch = 0
        
        logger.info(
            f"HardExampleMiner initialized: percentile={percentile}, "
            f"warmup={warmup_epochs} epochs, min_samples={min_samples}"
        )
    
    def step(self) -> None:
        """Increment epoch counter.
        
        Call this at the end of each training epoch to track progress
        through the warmup period.
        """
        self.current_epoch += 1
        logger.debug(f"HEM epoch stepped to {self.current_epoch}")
    
    def select_hard_examples(
        self,
        losses: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        num_classes: Optional[int] = None
    ) -> torch.Tensor:
        """Select indices of hard examples.
        
        Args:
            losses: Per-sample loss values, shape (B,) where B is batch size.
            labels: Optional class labels for class-balanced sampling,
                   shape (B,) with integer class indices.
            num_classes: Number of classes for balanced sampling. Required
                        if labels is provided.
        
        Returns:
            indices: Indices of selected hard examples, shape (K,) where
                    K is the number of selected examples.
        
        Raises:
            ValueError: If labels provided but num_classes not specified.
        """
        if losses.dim() != 1:
            raise ValueError(f"Losses must be 1D tensor, got shape {losses.shape}")
        
        batch_size = losses.shape[0]
        
        # Skip HEM during warmup - use all examples
        if self.current_epoch < self.warmup_epochs:
            logger.debug(f"Skipping HEM during warmup (epoch {self.current_epoch})")
            return torch.arange(batch_size, device=losses.device)
        
        # Determine number of examples to select
        k = max(int(batch_size * self.percentile), self.min_samples)
        k = min(k, batch_size)
        
        if self.max_samples is not None:
            k = min(k, self.max_samples)
        
        # Class-balanced HEM
        if labels is not None:
            if num_classes is None:
                raise ValueError("num_classes must be specified when using labels")
            
            return self._class_balanced_select(losses, labels, num_classes, k)
        
        # Standard HEM - select top-k highest losses
        _, indices = torch.topk(losses, k, sorted=False)
        logger.debug(f"Selected {k} hard examples from {batch_size} samples")
        
        return indices
    
    def _class_balanced_select(
        self,
        losses: torch.Tensor,
        labels: torch.Tensor,
        num_classes: int,
        total_k: int
    ) -> torch.Tensor:
        """Select hard examples with class balancing.
        
        Ensures each class is represented proportionally in the selected
        hard examples, preventing majority classes from dominating.
        
        Args:
            losses: Per-sample losses, shape (B,).
            labels: Class labels, shape (B,).
            num_classes: Total number of classes.
            total_k: Total number of examples to select.
        
        Returns:
            indices: Selected example indices, shape (K,).
        """
        device = losses.device
        selected_indices = []
        
        # Calculate per-class allocation
        # Use square root weighting to give more weight to minority classes
        class_counts = torch.bincount(labels, minlength=num_classes)
        class_weights = 1.0 / torch.sqrt(class_counts.float() + 1e-6)
        class_weights = class_weights / class_weights.sum() * total_k
        class_weights = torch.clamp(class_weights, min=1.0)
        
        # Select hard examples per class
        for c in range(num_classes):
            # Get indices for this class
            class_mask = labels == c
            class_indices = torch.nonzero(class_mask, as_tuple=True)[0]
            
            if len(class_indices) == 0:
                continue
            
            # Get losses for this class
            class_losses = losses[class_indices]
            
            # Number to select from this class
            k_c = min(
                int(class_weights[c].item()),
                len(class_indices)
            )
            k_c = max(k_c, 1)  # At least 1 if class exists
            
            # Select hardest from this class
            if k_c >= len(class_indices):
                # Select all if k_c >= available
                selected_from_class = class_indices
            else:
                _, topk_idx = torch.topk(class_losses, k_c, sorted=False)
                selected_from_class = class_indices[topk_idx]
            
            selected_indices.append(selected_from_class)
        
        # Concatenate all selected indices
        if len(selected_indices) == 0:
            # Fallback: select globally
            _, indices = torch.topk(losses, total_k, sorted=False)
            return indices
        
        all_selected = torch.cat(selected_indices, dim=0)
        
        # If we selected too many, trim by taking hardest overall
        if len(all_selected) > total_k:
            selected_losses = losses[all_selected]
            _, trim_idx = torch.topk(selected_losses, total_k, sorted=False)
            all_selected = all_selected[trim_idx]
        
        logger.debug(
            f"Class-balanced HEM: selected {len(all_selected)} examples "
            f"from {num_classes} classes"
        )
        
        return all_selected
    
    def compute_sample_weights(
        self,
        losses: torch.Tensor,
        beta: float = 0.5
    ) -> torch.Tensor:
        """Compute importance weights based on loss magnitude.
        
        Weights can be used for reweighted loss computation instead of
        hard selection. Higher loss samples get higher weights.
        
        Args:
            losses: Per-sample losses, shape (B,).
            beta: Temperature parameter controlling weight distribution.
                  Lower beta = more uniform weights.
                  Higher beta = more peaked on high-loss samples.
        
        Returns:
            weights: Importance weights, shape (B,), normalized to sum to B.
        """
        # Normalize losses to [0, 1]
        loss_min = losses.min()
        loss_max = losses.max()
        
        if loss_max - loss_min < 1e-8:
            # All losses are equal
            return torch.ones_like(losses)
        
        normalized_losses = (losses - loss_min) / (loss_max - loss_min)
        
        # Compute weights via exponential
        weights = torch.exp(beta * normalized_losses)
        
        # Normalize to sum to batch size
        weights = weights * len(weights) / weights.sum()
        
        return weights


class AdaptiveHardExampleMiner(HardExampleMiner):
    """Hard Example Miner with adaptive percentile scheduling.
    
    Automatically adjusts the difficulty threshold during training:
    - Start with easier examples (lower percentile)
    - Gradually increase difficulty (higher percentile)
    - Focus on hardest examples near convergence
    
    This curriculum learning approach can improve stability and
    final performance.
    
    Attributes:
        start_percentile: Initial percentile at epoch 0.
        end_percentile: Final percentile after rampup_epochs.
        rampup_epochs: Number of epochs to linearly interpolate.
    """
    
    def __init__(
        self,
        start_percentile: float = 0.1,
        end_percentile: float = 0.4,
        rampup_epochs: int = 10,
        warmup_epochs: int = 5,
        min_samples: int = 8,
        **kwargs
    ) -> None:
        """Initialize Adaptive HEM.
        
        Args:
            start_percentile: Initial fraction of hard examples (easier).
            end_percentile: Final fraction of hard examples (harder).
            rampup_epochs: Epochs to linearly interpolate between start/end.
            warmup_epochs: Epochs to skip HEM entirely.
            min_samples: Minimum samples per batch.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(
            percentile=start_percentile,
            warmup_epochs=warmup_epochs,
            min_samples=min_samples,
            **kwargs
        )
        
        self.start_percentile = start_percentile
        self.end_percentile = end_percentile
        self.rampup_epochs = rampup_epochs
        
        logger.info(
            f"AdaptiveHardExampleMiner: {start_percentile} -> {end_percentile} "
            f"over {rampup_epochs} epochs"
        )
    
    def step(self) -> None:
        """Update epoch counter and adjust percentile."""
        super().step()
        
        # Linear interpolation during rampup
        if self.current_epoch < self.rampup_epochs:
            progress = self.current_epoch / self.rampup_epochs
            self.percentile = self.start_percentile + progress * (
                self.end_percentile - self.start_percentile
            )
        else:
            self.percentile = self.end_percentile
        
        logger.debug(f"HEM percentile updated to {self.percentile:.3f}")
