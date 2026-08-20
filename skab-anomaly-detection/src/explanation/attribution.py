"""
Attribution methods for explaining anomaly detection predictions.

This module implements Integrated Gradients and other attribution
methods to explain which sensors and timesteps contribute most
to anomaly predictions.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class IntegratedGradientsAttribution:
    """
    Integrated Gradients attribution method for temporal models.
    
    Computes the integral of gradients along a path from a baseline
    input to the actual input, providing feature importance scores.
    
    Attributes:
        model: The model to explain (must be differentiable).
        baseline: Baseline input for IG computation.
        n_steps: Number of steps for Riemann approximation.
        device: Device for computation.
    
    Example:
        >>> ig = IntegratedGradientsAttribution(model, baseline="zeros")
        >>> attributions = ig.attribute(x_input, target=1)
    """
    
    def __init__(
        self,
        model: nn.Module,
        baseline: str = "zeros",
        n_steps: int = 50,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialize Integrated Gradients attributor.
        
        Args:
            model: PyTorch model to explain.
            baseline: Baseline type ("zeros", "mean", or tensor).
            n_steps: Number of interpolation steps.
            device: Device for computation (auto-detected if None).
        
        Raises:
            ValueError: If baseline type is invalid.
        """
        self.model = model
        self.n_steps = n_steps
        
        if device is None:
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
        
        self.baseline_type = baseline
        self._baseline_tensor: Optional[torch.Tensor] = None
    
    def _set_baseline(self, x: torch.Tensor) -> None:
        """
        Set baseline tensor based on input shape.
        
        Args:
            x: Input tensor to determine shape.
        """
        if self.baseline_type == "zeros":
            self._baseline_tensor = torch.zeros_like(x, device=self.device)
        elif self.baseline_type == "mean":
            # Use mean of training data if available, else zeros
            self._baseline_tensor = torch.zeros_like(x, device=self.device)
        elif isinstance(self.baseline_type, torch.Tensor):
            self._baseline_tensor = self.baseline_type.to(self.device)
        else:
            raise ValueError(f"Unknown baseline type: {self.baseline_type}")
    
    def _interpolate(
        self,
        baseline: torch.Tensor,
        inputs: torch.Tensor,
        alphas: torch.Tensor,
    ) -> torch.Tensor:
        """
        Interpolate between baseline and inputs.
        
        Args:
            baseline: Baseline tensor.
            inputs: Input tensor.
            alphas: Interpolation coefficients.
        
        Returns:
            Interpolated tensors of shape (n_steps, B, T, F).
        """
        # alphas: (n_steps,)
        # baseline, inputs: (B, T, F)
        # Output: (n_steps, B, T, F)
        delta = inputs - baseline
        interpolated = baseline.unsqueeze(0) + delta.unsqueeze(0) * alphas.view(-1, 1, 1, 1)
        return interpolated
    
    def attribute(
        self,
        x: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        return_convergence_delta: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute Integrated Gradients attribution.
        
        Args:
            x: Input tensor of shape (B, T, F).
            target: Target tensor for gradient computation.
                   If None, uses model output directly.
            return_convergence_delta: Whether to return convergence delta.
        
        Returns:
            Tuple of (attributions, convergence_delta).
            Attributions have same shape as input (B, T, F).
            Convergence delta is None if not requested.
        
        Raises:
            RuntimeError: If gradient computation fails.
        """
        self.model.eval()
        x = x.to(self.device)
        
        if self._baseline_tensor is None:
            self._set_baseline(x)
        
        baseline = self._baseline_tensor
        B, T, F = x.shape
        
        # Generate alphas for Riemann sum
        alphas = torch.linspace(0.0, 1.0, self.n_steps + 1, device=self.device)
        
        # Interpolate
        interpolated = self._interpolate(baseline, x, alphas)  # (n_steps+1, B, T, F)
        
        # Flatten for batch processing
        interpolated_flat = interpolated.view(-1, T, F)  # ((n_steps+1)*B, T, F)
        
        # Compute gradients at each interpolated point
        attributions_list = []
        
        with torch.enable_grad():
            for i in range(len(alphas)):
                interp_batch = interpolated[i:i+1].reshape(-1, T, F)
                interp_batch.requires_grad_(True)
                
                # Forward pass
                output = self.model(interp_batch)
                
                # Get scalar loss for gradient
                if target is not None:
                    # Use target to compute gradient
                    if output.dim() > 1:
                        loss = output.gather(1, target.unsqueeze(1)).sum()
                    else:
                        loss = (output * target).sum()
                else:
                    # Use sum of outputs
                    loss = output.sum()
                
                # Compute gradients
                grad = torch.autograd.grad(
                    loss,
                    interp_batch,
                    retain_graph=False,
                    create_graph=False,
                    only_inputs=True,
                )[0]  # (B, T, F)
                
                attributions_list.append(grad)
        
        # Stack attributions: (n_steps+1, B, T, F)
        attributions_stack = torch.stack(attributions_list, dim=0)
        
        # Riemann sum (trapezoidal rule)
        # IG = (x - baseline) * avg(gradients)
        avg_gradients = attributions_stack[:-1].mean(dim=0)  # (B, T, F)
        attributions = (x - baseline) * avg_gradients
        
        # Convergence delta (approximation error)
        convergence_delta = None
        if return_convergence_delta:
            last_grad = attributions_stack[-1]
            convergence_delta = (last_grad - attributions_stack[0]).abs().sum()
        
        return attributions, convergence_delta
    
    def attribute_batch(
        self,
        dataloader: DataLoader,
        max_samples: int = 100,
    ) -> Dict[str, np.ndarray]:
        """
        Compute attributions for a batch of samples.
        
        Args:
            dataloader: DataLoader with input tensors.
            max_samples: Maximum number of samples to process.
        
        Returns:
            Dictionary with attribution statistics:
            - 'mean_attribution': Mean attribution per sensor
            - 'std_attribution': Standard deviation
            - 'max_attribution': Maximum attribution per sensor
            - 'sample_attributions': Individual sample attributions
        """
        self.model.eval()
        
        all_attributions: List[np.ndarray] = []
        all_inputs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        
        samples_processed = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if samples_processed >= max_samples:
                    break
                
                # Handle different batch formats
                if isinstance(batch, dict):
                    x = batch["window"]
                    y = batch.get("label", None)
                elif isinstance(batch, (tuple, list)):
                    x = batch[0]
                    y = batch[1] if len(batch) > 1 else None
                else:
                    x = batch
                    y = None
                
                x = x.to(self.device)
                
                # Compute attribution
                attr, _ = self.attribute(x, target=y)
                
                all_attributions.append(attr.cpu().numpy())
                all_inputs.append(x.cpu().numpy())
                if y is not None:
                    all_targets.append(y.cpu().numpy())
                
                samples_processed += x.shape[0]
        
        # Concatenate
        attributions_np = np.concatenate(all_attributions, axis=0)
        inputs_np = np.concatenate(all_inputs, axis=0)
        
        # Aggregate by sensor channel
        # attributions: (N, T, F) -> aggregate over T
        mean_attr_per_sensor = attributions_np.mean(axis=(0, 1))  # (F,)
        std_attr_per_sensor = attributions_np.std(axis=(0, 1))
        max_attr_per_sensor = np.abs(attributions_np).max(axis=(0, 1))
        
        return {
            "mean_attribution": mean_attr_per_sensor,
            "std_attribution": std_attr_per_sensor,
            "max_attribution": max_attr_per_sensor,
            "sample_attributions": attributions_np,
            "inputs": inputs_np,
        }


def compute_sensor_attribution(
    model: nn.Module,
    x: torch.Tensor,
    sensor_names: List[str],
    baseline: str = "zeros",
    n_steps: int = 50,
) -> Dict[str, float]:
    """
    Compute sensor-level attribution scores.
    
    Args:
        model: Trained anomaly detection model.
        x: Input window tensor (B, T, F) or (T, F).
        sensor_names: List of sensor channel names.
        baseline: Baseline type for IG.
        n_steps: Number of IG steps.
    
    Returns:
        Dictionary mapping sensor names to attribution scores.
    
    Example:
        >>> scores = compute_sensor_attribution(model, window, sensor_names)
        >>> print(f"Most important sensor: {max(scores, key=scores.get)}")
    """
    if x.dim() == 2:
        x = x.unsqueeze(0)  # Add batch dimension
    
    ig = IntegratedGradientsAttribution(model, baseline=baseline, n_steps=n_steps)
    attributions, _ = ig.attribute(x)
    
    # Aggregate over time and batch
    # attributions: (B, T, F)
    attr_per_sensor = attributions.abs().mean(dim=(0, 1)).cpu().numpy()
    
    return {
        name: float(score)
        for name, score in zip(sensor_names, attr_per_sensor)
    }


def explain_prediction(
    model: nn.Module,
    x: torch.Tensor,
    prediction: torch.Tensor,
    sensor_names: List[str],
    timestep: Optional[int] = None,
    top_k: int = 3,
) -> str:
    """
    Generate human-readable explanation for a prediction.
    
    Args:
        model: Trained model.
        x: Input window (T, F) or (B, T, F).
        prediction: Model prediction (scalar or vector).
        sensor_names: List of sensor names.
        timestep: Specific timestep to explain (None for all).
        top_k: Number of top contributing sensors to report.
    
    Returns:
        Human-readable explanation string.
    
    Example:
        >>> explanation = explain_prediction(model, window, pred, sensor_names)
        >>> print(explanation)
        "Anomaly detected. Top contributing sensors: Pressure (0.45), 
         Current (0.32), Temperature (0.18)."
    """
    if x.dim() == 2:
        x = x.unsqueeze(0)
        prediction = prediction.unsqueeze(0) if prediction.dim() == 0 else prediction
    
    # Compute attributions
    ig = IntegratedGradientsAttribution(model)
    attributions, _ = ig.attribute(x)
    
    # Select timestep
    if timestep is not None:
        attr_t = attributions[0, timestep, :].abs()
    else:
        # Average over all timesteps
        attr_t = attributions[0].abs().mean(dim=0)
    
    # Get top-k sensors
    top_indices = attr_t.argsort(descending=True)[:top_k].cpu().numpy()
    
    # Build explanation
    is_anomaly = prediction.item() > 0.5 if prediction.dim() == 0 else prediction.argmax().item() == 1
    
    status = "ANOMALY DETECTED" if is_anomaly else "Normal operation"
    
    sensor_contributions = [
        f"{sensor_names[i]} ({attr_t[i].item():.3f})"
        for i in top_indices
    ]
    
    explanation = (
        f"{status}. Top {top_k} contributing sensors: "
        f"{', '.join(sensor_contributions)}."
    )
    
    return explanation
