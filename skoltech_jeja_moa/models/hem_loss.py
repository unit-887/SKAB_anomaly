"""
Hard Example Mining (HEM) Loss Wrapper for Expert Training.

This module implements Hard Example Mining to force specialist networks
to focus on the most challenging samples during training. Instead of
backpropagating on all samples equally, HEM selects only the top p% of
samples with the highest reconstruction/prediction error.

Key Benefits:
    1. Focuses learning on early-stage failure boundaries
    2. Prevents model from learning trivial "background noise" patterns
    3. Improves detection sensitivity for subtle anomalies
    4. Reduces overfitting to easy negative samples

Mathematical Formulation:
    Given batch of B samples with losses L = {l_1, l_2, ..., l_B}:
    
    1. Sort losses in descending order: L_sorted = sort(L, descending=True)
    
    2. Select top-k hardest examples where k = ceil(B * p / 100):
       L_hard = {l_(1), l_(2), ..., l_(k)}
    
    3. Compute HEM loss only on hard examples:
       L_HEM = (1/k) * Σ_{i=1}^{k} l_(i)
    
    4. Backpropagate L_HEM (ignore easy examples)

Usage Pattern:
    hem_loss = HardExampleMiningLoss(percentile=20)  # Top 20% hardest
    loss = hem_loss(predictions, labels)
    loss.backward()
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any


class HardExampleMiningLoss(nn.Module):
    """
    Hard Example Mining (HEM) Loss Wrapper.
    
    Wraps any base loss function (BCE, MSE, etc.) and applies hard example
    mining to focus training on the most challenging samples in each batch.
    
    Attributes:
        percentile (float): Percentage of hardest examples to use (0-100).
        base_loss_fn: The underlying loss function to wrap.
        min_hard_samples (int): Minimum number of hard samples to ensure
                               gradient flow even with small percentiles.
    """
    
    def __init__(
        self,
        percentile: float = 20.0,
        base_loss_fn: Optional[nn.Module] = None,
        min_hard_samples: int = 2,
        reduction: str = 'mean'
    ) -> None:
        """
        Initialize HEM loss wrapper.
        
        Args:
            percentile: Percentage of hardest examples to backpropagate on.
                       Higher values (e.g., 50) = more samples, lower selectivity.
                       Lower values (e.g., 10) = very selective, only hardest.
            base_loss_fn: Base loss function. If None, uses BCEWithLogitsLoss.
            min_hard_samples: Minimum number of hard samples to ensure stable gradients.
            reduction: How to reduce loss over hard samples ('mean' or 'sum').
        """
        super().__init__()
        
        if not 0.0 < percentile <= 100.0:
            raise ValueError(
                f"Percentile must be in range (0, 100], got {percentile}"
            )
        
        self.percentile: float = percentile
        self.base_loss_fn: nn.Module = (
            base_loss_fn if base_loss_fn is not None 
            else nn.BCEWithLogitsLoss(reduction='none')
        )
        self.min_hard_samples: int = min_hard_samples
        self.reduction: str = reduction
        
        # Cache for tracking statistics
        self.stats: Dict[str, float] = {
            'total_batches': 0,
            'avg_hard_samples': 0.0,
            'avg_loss_all': 0.0,
            'avg_loss_hard': 0.0
        }
    
    def forward(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor,
        return_mask: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute Hard Example Mining loss.
        
        Args:
            predictions: Model predictions of shape (B, *) where B is batch size.
                        Can be (B, 1) for sequence-level or (B, T) for temporal.
            targets: Ground truth targets of same shape as predictions.
            return_mask: Whether to return binary mask of selected hard examples.
        
        Returns:
            Tuple of:
                - loss: HEM loss value (scalar tensor).
                - hard_mask: Binary mask indicating which samples were selected
                            as hard examples (only if return_mask=True).
        
        Raises:
            RuntimeError: If predictions and targets have mismatched shapes.
        """
        # Validate input shapes
        if predictions.shape != targets.shape:
            raise RuntimeError(
                f"Predictions shape {predictions.shape} != "
                f"Targets shape {targets.shape}"
            )
        
        # Ensure predictions are floats for loss computation
        predictions = predictions.float()
        targets = targets.float()
        
        # Compute per-sample loss (no reduction yet)
        per_sample_loss: torch.Tensor = self.base_loss_fn(predictions, targets)
        
        # Handle different dimensional cases
        if per_sample_loss.dim() == 1:
            # Already per-sample: shape (B,)
            sample_losses = per_sample_loss
        elif per_sample_loss.dim() == 2:
            # Reduce temporal dimension: (B, T) -> (B,)
            sample_losses = per_sample_loss.mean(dim=1)
        else:
            # Flatten all dimensions except batch: (B, *) -> (B,)
            sample_losses = per_sample_loss.view(per_sample_loss.size(0), -1).mean(dim=1)
        
        B: int = sample_losses.shape[0]
        
        # Determine number of hard examples to select
        num_hard: int = max(
            self.min_hard_samples,
            int(torch.ceil(torch.tensor(B * self.percentile / 100.0)).item())
        )
        num_hard = min(num_hard, B)  # Cannot exceed batch size
        
        # Find indices of top-k hardest examples
        # Sort in descending order and take top-k
        _, top_indices = torch.topk(sample_losses, k=num_hard, sorted=False)
        
        # Create mask for hard examples
        hard_mask: torch.Tensor = torch.zeros(B, dtype=torch.bool, device=predictions.device)
        hard_mask[top_indices] = True
        
        # Extract hard example losses
        hard_losses: torch.Tensor = per_sample_loss[hard_mask]
        
        # Apply reduction to hard losses only
        if self.reduction == 'mean':
            loss: torch.Tensor = hard_losses.mean()
        elif self.reduction == 'sum':
            loss = hard_losses.sum()
        else:
            raise ValueError(f"Unknown reduction mode: {self.reduction}")
        
        # Update running statistics
        self._update_stats(sample_losses, hard_losses, num_hard)
        
        if return_mask:
            return loss, hard_mask
        else:
            return loss, None
    
    def _update_stats(
        self, 
        all_losses: torch.Tensor, 
        hard_losses: torch.Tensor,
        num_hard: int
    ) -> None:
        """
        Update running statistics for monitoring HEM behavior.
        
        Args:
            all_losses: Per-sample losses for entire batch.
            hard_losses: Losses for selected hard examples only.
            num_hard: Number of hard examples selected.
        """
        # Exponential moving average for statistics
        alpha: float = 0.9  # Smoothing factor
        
        total_batches: int = self.stats['total_batches'] + 1
        avg_hard_samples: float = self.stats['avg_hard_samples']
        avg_loss_all: float = self.stats['avg_loss_all']
        avg_loss_hard: float = self.stats['avg_loss_hard']
        
        # Update with exponential smoothing
        current_avg_hard: float = float(hard_losses.numel())
        current_avg_all: float = float(all_losses.mean().item())
        current_avg_hard_loss: float = float(hard_losses.mean().item())
        
        self.stats['total_batches'] = total_batches
        self.stats['avg_hard_samples'] = (
            alpha * avg_hard_samples + (1 - alpha) * current_avg_hard
        )
        self.stats['avg_loss_all'] = (
            alpha * avg_loss_all + (1 - alpha) * current_avg_all
        )
        self.stats['avg_loss_hard'] = (
            alpha * avg_loss_hard + (1 - alpha) * current_avg_hard_loss
        )
    
    def get_stats(self) -> Dict[str, float]:
        """
        Retrieve current HEM statistics.
        
        Returns:
            Dictionary with training statistics.
        """
        return self.stats.copy()
    
    def reset_stats(self) -> None:
        """Reset all tracked statistics."""
        self.stats = {
            'total_batches': 0,
            'avg_hard_samples': 0.0,
            'avg_loss_all': 0.0,
            'avg_loss_hard': 0.0
        }


class AdaptiveHEMLoss(HardExampleMiningLoss):
    """
    Adaptive Hard Example Mining with dynamic percentile adjustment.
    
    Automatically adjusts the hardness percentile based on training
    progress to maintain optimal learning difficulty throughout training.
    
    Strategy:
        - Start with higher percentile (more samples) for warm-up
        - Gradually decrease to focus on harder examples
        - Adjust based on loss plateau detection
    
    Mathematical Formulation:
        percentile(t) = base_percentile * decay^(t / step_size)
        
        where:
            t = current training step
            decay = decay factor (e.g., 0.95)
            step_size = steps between adjustments
    """
    
    def __init__(
        self,
        base_percentile: float = 30.0,
        decay_factor: float = 0.95,
        adjustment_step: int = 100,
        min_percentile: float = 10.0,
        **kwargs: Any
    ) -> None:
        """
        Initialize adaptive HEM loss.
        
        Args:
            base_percentile: Starting percentile value.
            decay_factor: Multiplicative decay factor per adjustment.
            adjustment_step: Number of steps between percentile adjustments.
            min_percentile: Minimum percentile to prevent over-focusing.
            **kwargs: Additional arguments passed to HardExampleMiningLoss.
        """
        super().__init__(percentile=base_percentile, **kwargs)
        
        self.base_percentile: float = base_percentile
        self.decay_factor: float = decay_factor
        self.adjustment_step: int = adjustment_step
        self.min_percentile: float = min_percentile
        
        self.current_step: int = 0
        self.current_percentile: float = base_percentile
    
    def step(self) -> None:
        """
        Perform one optimization step and potentially adjust percentile.
        
        Should be called after each training batch.
        """
        self.current_step += 1
        
        # Check if adjustment is due
        if self.current_step % self.adjustment_step == 0:
            # Decay percentile
            new_percentile: float = self.current_percentile * self.decay_factor
            
            # Clamp to minimum
            self.current_percentile = max(new_percentile, self.min_percentile)
            
            # Update actual percentile used by parent class
            self.percentile = self.current_percentile
    
    def get_current_percentile(self) -> float:
        """
        Get the current active percentile.
        
        Returns:
            Current percentile value being used.
        """
        return self.percentile
    
    def get_progress(self) -> float:
        """
        Get training progress as ratio of current to base percentile.
        
        Returns:
            Progress value in [0, 1] where 1 = start of training.
        """
        return self.current_percentile / self.base_percentile


class BalancedHEMLoss(HardExampleMiningLoss):
    """
    Balanced Hard Example Mining ensuring equal positive/negative representation.
    
    Standard HEM might select only hard negatives and ignore hard positives
    (or vice versa). This variant ensures balanced selection from both classes.
    
    Strategy:
        1. Separate samples into positive and negative groups
        2. Select top-k/2 hardest from each group
        3. Combine for balanced hard example set
    """
    
    def __init__(
        self,
        percentile: float = 20.0,
        balance_strategy: str = 'equal',
        **kwargs: Any
    ) -> None:
        """
        Initialize balanced HEM loss.
        
        Args:
            percentile: Base percentage of hardest examples.
            balance_strategy: Strategy for balancing ('equal' or 'proportional').
            **kwargs: Additional arguments to parent class.
        """
        super().__init__(percentile=percentile, **kwargs)
        
        self.balance_strategy: str = balance_strategy
    
    def forward(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor,
        return_mask: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute balanced HEM loss.
        
        Args:
            predictions: Model predictions.
            targets: Ground truth targets (binary: 0 or 1).
            return_mask: Whether to return selection mask.
        
        Returns:
            Tuple of (loss, hard_mask).
        """
        # Compute per-sample losses
        per_sample_loss: torch.Tensor = self.base_loss_fn(predictions, targets)
        
        if per_sample_loss.dim() >= 2:
            sample_losses = per_sample_loss.view(per_sample_loss.size(0), -1).mean(dim=1)
        else:
            sample_losses = per_sample_loss
        
        B: int = sample_losses.shape[0]
        
        # Separate into positive and negative samples
        targets_flat: torch.Tensor = targets.view(B, -1).mean(dim=1)
        positive_mask: torch.Tensor = (targets_flat > 0.5)
        negative_mask: torch.Tensor = ~positive_mask
        
        num_positive: int = positive_mask.sum().item()
        num_negative: int = negative_mask.sum().item()
        
        # Calculate samples to select from each class
        total_hard: int = max(
            self.min_hard_samples,
            int(torch.ceil(torch.tensor(B * self.percentile / 100.0)).item())
        )
        
        if self.balance_strategy == 'equal':
            # Equal split between positive and negative
            hard_from_positive: int = total_hard // 2
            hard_from_negative: int = total_hard - hard_from_positive
        else:  # proportional
            # Proportional to class presence
            if num_positive > 0 and num_negative > 0:
                pos_ratio: float = num_positive / (num_positive + num_negative)
                hard_from_positive = max(1, int(total_hard * pos_ratio))
                hard_from_negative = total_hard - hard_from_positive
            else:
                hard_from_positive = total_hard if num_positive > 0 else 0
                hard_from_negative = total_hard if num_negative > 0 else 0
        
        # Select hardest from each class
        hard_mask: torch.Tensor = torch.zeros(B, dtype=torch.bool, device=predictions.device)
        
        if num_positive > 0:
            pos_losses: torch.Tensor = sample_losses[positive_mask]
            num_select_pos: int = min(hard_from_positive, num_positive)
            if num_select_pos > 0:
                _, pos_top_indices = torch.topk(pos_losses, k=num_select_pos, sorted=False)
                # Map back to original indices
                original_pos_indices: torch.Tensor = torch.where(positive_mask)[0]
                hard_mask[original_pos_indices[pos_top_indices]] = True
        
        if num_negative > 0:
            neg_losses: torch.Tensor = sample_losses[negative_mask]
            num_select_neg: int = min(hard_from_negative, num_negative)
            if num_select_neg > 0:
                _, neg_top_indices = torch.topk(neg_losses, k=num_select_neg, sorted=False)
                original_neg_indices: torch.Tensor = torch.where(negative_mask)[0]
                hard_mask[original_neg_indices[neg_top_indices]] = True
        
        # Compute loss on selected hard examples
        hard_losses: torch.Tensor = per_sample_loss[hard_mask]
        
        if hard_losses.numel() == 0:
            # Edge case: no hard examples selected
            loss: torch.Tensor = per_sample_loss.mean()
        elif self.reduction == 'mean':
            loss = hard_losses.mean()
        else:
            loss = hard_losses.sum()
        
        self._update_stats(sample_losses, hard_losses, hard_mask.sum().item())
        
        if return_mask:
            return loss, hard_mask
        else:
            return loss, None


if __name__ == '__main__':
    # Test HEM loss
    print("Hard Example Mining (HEM) Loss Module")
    print("=" * 60)
    
    # Create dummy predictions and labels
    B: int = 32
    predictions = torch.rand(B, 1)  # Random predictions in [0, 1]
    targets = torch.randint(0, 2, (B, 1)).float()  # Binary labels
    
    # Initialize HEM loss
    hem_loss = HardExampleMiningLoss(percentile=20.0)
    
    # Compute loss
    loss, mask = hem_loss(predictions, targets, return_mask=True)
    
    print(f"Batch size: {B}")
    print(f"Percentile: {hem_loss.percentile}%")
    print(f"Number of hard examples: {mask.sum().item()}")
    print(f"HEM Loss: {loss.item():.4f}")
    print(f"\nStatistics: {hem_loss.get_stats()}")
    
    # Test adaptive HEM
    print("\n" + "-" * 40)
    print("Testing Adaptive HEM:")
    
    adaptive_hem = AdaptiveHEMLoss(
        base_percentile=30.0,
        decay_factor=0.95,
        adjustment_step=10,
        min_percentile=10.0
    )
    
    for step in range(30):
        loss, _ = adaptive_hem(predictions, targets)
        adaptive_hem.step()
        
        if step % 10 == 0:
            print(f"Step {step}: Percentile = {adaptive_hem.get_current_percentile():.2f}%")
    
    print("\n" + "=" * 60)
