"""Training callbacks for early stopping, checkpointing, and logging."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class Callback(ABC):
    """Base callback class."""

    def on_epoch_start(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_start(self, batch_idx: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the start of each batch."""
        pass

    def on_batch_end(self, batch_idx: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the end of each batch."""
        pass

    def on_train_begin(self, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the beginning of training."""
        pass

    def on_train_end(self, logs: Optional[Dict[str, float]] = None) -> None:
        """Called at the end of training."""
        pass


class EarlyStopping(Callback):
    """Early stopping callback with patience.

    Monitors a specified metric and stops training if it doesn't improve
    for a given number of epochs.

    Attributes:
        monitor: Metric name to monitor (e.g., 'val_loss').
        patience: Number of epochs with no improvement after which training stops.
        mode: 'min' for loss metrics, 'max' for accuracy/F1 metrics.
        min_delta: Minimum change in monitored quantity to qualify as improvement.
        restore_best_weights: Whether to restore model weights from best epoch.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 1e-4,
        restore_best_weights: bool = True,
    ) -> None:
        """Initialize EarlyStopping callback.

        Args:
            monitor: Metric name to monitor.
            patience: Patience epochs.
            mode: 'min' or 'max'.
            min_delta: Minimum improvement threshold.
            restore_best_weights: Restore best weights on stop.
        """
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best_value: Optional[float] = None
        self.wait: int = 0
        self.best_epoch: int = 0
        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.stopped: bool = False

        if mode not in ["min", "max"]:
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")

    def _is_improvement(self, current: float, best: float) -> bool:
        """Check if current value is an improvement over best."""
        if self.mode == "min":
            return current < best - self.min_delta
        else:
            return current > best + self.min_delta

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Check for early stopping condition.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        if logs is None or self.monitor not in logs:
            logger.warning(f"Metric '{self.monitor}' not found in logs")
            return

        current = logs[self.monitor]

        if self.best_value is None:
            self.best_value = current
            self.best_epoch = epoch
            self.wait = 0
            logger.info(f"Initial {self.monitor}: {current:.6f}")
        elif self._is_improvement(current, self.best_value):
            self.best_value = current
            self.best_epoch = epoch
            self.wait = 0
            logger.info(f"{self.monitor} improved to {current:.6f} at epoch {epoch}")
        else:
            self.wait += 1
            logger.info(f"{self.monitor} did not improve ({self.wait}/{self.patience})")

            if self.wait >= self.patience:
                self.stopped = True
                logger.info(f"Early stopping triggered at epoch {epoch}")

    def get_best_state(self) -> Optional[Dict[str, torch.Tensor]]:
        """Return the best model state saved."""
        return self.best_state

    def set_best_state(self, state: Dict[str, torch.Tensor]) -> None:
        """Save the current model state as best.

        Args:
            state: Model state dict to save.
        """
        if self.best_value is not None:
            self.best_state = {k: v.cpu().clone() for k, v in state.items()}


class ModelCheckpoint(Callback):
    """Model checkpoint callback.

    Saves model checkpoints based on monitored metrics.

    Attributes:
        filepath: Directory path to save checkpoints.
        monitor: Metric name to monitor.
        mode: 'min' or 'max'.
        save_top_k: Number of best checkpoints to keep.
        save_last: Whether to always save the last checkpoint.
        verbose: Whether to print checkpoint messages.
    """

    def __init__(
        self,
        filepath: Path,
        monitor: str = "val_loss",
        mode: str = "min",
        save_top_k: int = 3,
        save_last: bool = True,
        verbose: bool = True,
    ) -> None:
        """Initialize ModelCheckpoint callback.

        Args:
            filepath: Directory to save checkpoints.
            monitor: Metric to monitor.
            mode: 'min' or 'max'.
            save_top_k: Number of top checkpoints to keep.
            save_last: Save last epoch checkpoint.
            verbose: Print messages.
        """
        super().__init__()
        self.filepath = Path(filepath)
        self.filepath.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_top_k = save_top_k
        self.save_last = save_last
        self.verbose = verbose

        self.saved_checkpoints: List[Tuple[float, Path]] = []

        if mode not in ["min", "max"]:
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")

    def _is_better(self, current: float, best: float) -> bool:
        """Check if current is better than best."""
        if self.mode == "min":
            return current < best
        else:
            return current > best

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Save checkpoint if metric improves.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        if logs is None or self.monitor not in logs:
            return

        current = logs[self.monitor]
        checkpoint_name = f"checkpoint_epoch{epoch:03d}_{self.monitor}{current:.4f}.pt"
        checkpoint_path = self.filepath / checkpoint_name

        # Save if top-k or first checkpoints
        should_save = len(self.saved_checkpoints) < self.save_top_k

        if not should_save:
            # Check if current is better than worst saved
            worst_val = max(self.saved_checkpoints, key=lambda x: x[0] if self.mode == "min" else -x[0])[0]
            should_save = self._is_better(current, worst_val)

        if should_save:
            # Will be saved by trainer with model state
            self.saved_checkpoints.append((current, checkpoint_path))
            self.saved_checkpoints.sort(key=lambda x: x[0] if self.mode == "min" else -x[0])

            # Remove worst if exceeding top-k
            if len(self.saved_checkpoints) > self.save_top_k:
                _, removed_path = self.saved_checkpoints.pop()
                if removed_path.exists():
                    removed_path.unlink()

            if self.verbose:
                logger.info(f"Saved checkpoint: {checkpoint_path}")

    def get_best_checkpoint(self) -> Optional[Path]:
        """Return path to best checkpoint."""
        if not self.saved_checkpoints:
            return None
        return self.saved_checkpoints[0][1]


class LearningRateScheduler(Callback):
    """Learning rate scheduler callback.

    Supports warmup and various decay schedules.

    Attributes:
        optimizer: PyTorch optimizer.
        schedule_type: Type of schedule ('warmup_cosine', 'step', 'linear').
        warmup_epochs: Number of warmup epochs.
        total_epochs: Total training epochs.
        base_lr: Base learning rate.
        min_lr: Minimum learning rate.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        schedule_type: str = "warmup_cosine",
        warmup_epochs: int = 5,
        total_epochs: int = 100,
        base_lr: float = 1e-3,
        min_lr: float = 1e-6,
        step_size: int = 30,
        gamma: float = 0.1,
    ) -> None:
        """Initialize LR scheduler.

        Args:
            optimizer: PyTorch optimizer.
            schedule_type: Schedule type.
            warmup_epochs: Warmup duration.
            total_epochs: Total epochs.
            base_lr: Base learning rate.
            min_lr: Minimum learning rate.
            step_size: Step decay interval.
            gamma: Step decay factor.
        """
        super().__init__()
        self.optimizer = optimizer
        self.schedule_type = schedule_type
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.step_size = step_size
        self.gamma = gamma

        self.current_epoch = 0

    def _get_lr(self, epoch: int) -> float:
        """Compute learning rate for given epoch.

        Args:
            epoch: Current epoch.

        Returns:
            Learning rate value.
        """
        if epoch < self.warmup_epochs:
            # Linear warmup
            return self.base_lr * (epoch + 1) / self.warmup_epochs

        if self.schedule_type == "cosine":
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))

        elif self.schedule_type == "step":
            # Step decay
            steps = (epoch - self.warmup_epochs) // self.step_size
            return max(self.base_lr * (self.gamma ** steps), self.min_lr)

        elif self.schedule_type == "linear":
            # Linear decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return self.base_lr - progress * (self.base_lr - self.min_lr)

        else:
            return self.base_lr

    def on_epoch_start(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Update learning rate at epoch start.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        lr = self._get_lr(epoch)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        if epoch % 5 == 0 or epoch < 5:
            logger.info(f"Epoch {epoch}: learning rate = {lr:.6f}")


class GumbelAnnealing(Callback):
    """Gumbel-Softmax temperature annealing callback.

    Gradually reduces temperature from initial to final value.

    Attributes:
        router: Router module with temperature attribute.
        initial_tau: Starting temperature.
        final_tau: Ending temperature.
        anneal_epochs: Number of epochs to anneal over.
    """

    def __init__(
        self,
        router: torch.nn.Module,
        initial_tau: float = 1.0,
        final_tau: float = 0.1,
        anneal_epochs: int = 50,
    ) -> None:
        """Initialize Gumbel annealing.

        Args:
            router: Router module.
            initial_tau: Initial temperature.
            final_tau: Final temperature.
            anneal_epochs: Annealing duration.
        """
        super().__init__()
        self.router = router
        self.initial_tau = initial_tau
        self.final_tau = final_tau
        self.anneal_epochs = anneal_epochs

    def on_epoch_start(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Update Gumbel temperature.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        if epoch < self.anneal_epochs:
            tau = self.initial_tau - (self.initial_tau - self.final_tau) * (epoch / self.anneal_epochs)
        else:
            tau = self.final_tau

        if hasattr(self.router, "tau"):
            self.router.tau = tau

        if epoch % 5 == 0:
            logger.info(f"Epoch {epoch}: Gumbel tau = {tau:.4f}")


class MetricsLogger(Callback):
    """Metrics logging callback.

    Logs training and validation metrics to file.

    Attributes:
        log_file: Path to log file.
        metrics_history: Dictionary of metric histories.
    """

    def __init__(self, log_file: Path) -> None:
        """Initialize metrics logger.

        Args:
            log_file: Path to save metrics.
        """
        super().__init__()
        self.log_file = Path(log_file)
        self.metrics_history: Dict[str, List[float]] = {}

        # Create header
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Log epoch metrics.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        if logs is None:
            return

        # Store history
        for key, value in logs.items():
            if key not in self.metrics_history:
                self.metrics_history[key] = []
            self.metrics_history[key].append(value)

        # Append to file
        with open(self.log_file, "a") as f:
            if epoch == 0:
                header = "epoch," + ",".join(logs.keys())
                f.write(header + "\n")

            line = f"{epoch}," + ",".join(f"{v:.6f}" for v in logs.values())
            f.write(line + "\n")

        logger.info(f"Epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in logs.items()))


class TrainingMonitor(Callback):
    """Training monitoring callback.

    Tracks gradients, losses, and other training dynamics.

    Attributes:
        model: Model to monitor.
        log_interval: Frequency of detailed logging.
    """

    def __init__(self, model: torch.nn.Module, log_interval: int = 10) -> None:
        """Initialize training monitor.

        Args:
            model: Model to monitor.
            log_interval: Logging frequency.
        """
        super().__init__()
        self.model = model
        self.log_interval = log_interval
        self.batch_losses: List[float] = []

    def on_batch_end(self, batch_idx: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Monitor batch metrics.

        Args:
            batch_idx: Current batch index.
            logs: Dictionary of metrics.
        """
        if logs is None:
            return

        if "loss" in logs:
            self.batch_losses.append(logs["loss"])

        if batch_idx % self.log_interval == 0 and batch_idx > 0:
            avg_loss = np.mean(self.batch_losses[-self.log_interval :])
            logger.debug(f"Batch {batch_idx}: avg_loss={avg_loss:.4f}")

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        """Reset batch tracking.

        Args:
            epoch: Current epoch number.
            logs: Dictionary of metrics.
        """
        self.batch_losses = []
