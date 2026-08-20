"""Phase 2: Probabilistic Expert Training with Hard Example Mining.

Trains the mixture-of-specialists experts using Gaussian NLL loss.
Implements class-balanced Hard Example Mining (HEM) with warmup.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.windowing import SlidingWindowGenerator
from src.models.encoder import CHARMJPAEncoder
from src.models.experts import ProbabilisticExpert, MixtureOfSpecialists
from src.training.losses import gaussian_nll_loss
from src.training.hem import HardExampleMiner
from src.training.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LearningRateScheduler,
    MetricsLogger,
)
from src.utils.seeding import set_seed as set_all_seeds

logger = logging.getLogger(__name__)


class Phase2Trainer:
    """Trainer for Phase 2: Expert Training.

    Trains probabilistic specialist experts to model different fault types
    using Gaussian negative log-likelihood loss with hard example mining.

    Attributes:
        encoder: Frozen JEPA encoder.
        experts: Mixture of specialists module.
        config: Training configuration.
        device: Training device.
    """

    def __init__(
        self,
        encoder: CHARMJPAEncoder,
        experts: MixtureOfSpecialists,
        config: Dict[str, Any],
        device: torch.device,
    ) -> None:
        """Initialize Phase 2 trainer.

        Args:
            encoder: Pretrained JEPA encoder (frozen).
            experts: Mixture of specialists module.
            config: Training configuration.
            device: Training device.
        """
        self.encoder = encoder.to(device)
        self.encoder.eval()  # Frozen
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.experts = experts.to(device)
        self.config = config
        self.device = device

        # Optimizer for experts only
        self.optimizer = torch.optim.AdamW(
            self.experts.parameters(),
            lr=config.get("lr", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        # HEM configuration
        self.hem_percentile = config.get("hem_percentile", 0.25)  # Top 25% hardest
        self.hem_warmup_epochs = config.get("hem_warmup_epochs", 5)
        self.huber_delta = config.get("huber_delta", 1.0)

        # Gradient clipping
        self.grad_clip = config.get("grad_clip", 1.0)

        # Class weights for balancing
        self.class_weights = config.get("class_weights", None)

        # Training state
        self.callbacks: List[Callback] = []
        self.logs_history: Dict[str, List[float]] = {}

    def add_callback(self, callback: Callback) -> None:
        """Add training callback."""
        self.callbacks.append(callback)

    def _trigger_callbacks(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Trigger callback method."""
        for callback in self.callbacks:
            getattr(callback, method)(*args, **kwargs)

    def _compute_expert_losses(
        self,
        Z_c: torch.Tensor,
        Z_t: torch.Tensor,
        fault_types: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute expert losses with optional HEM.

        Args:
            Z_c: Context latents (B x L_c x d).
            Z_t: Target latents (B x L_t x d).
            fault_types: Fault type labels (B,).

        Returns:
            Tuple of (total_loss, metrics_dict).
        """
        B = Z_c.shape[0]

        # Get expert predictions
        mu_list = []
        logvar_list = []

        for k in range(self.experts.num_experts):
            mu_k, logvar_k = self.experts.experts[k](Z_c)
            mu_list.append(mu_k.unsqueeze(1))  # B x 1 x L_t x d
            logvar_list.append(logvar_k.unsqueeze(1))

        mu_all = torch.cat(mu_list, dim=1)  # B x K x L_t x d
        logvar_all = torch.cat(logvar_list, dim=1)  # B x K x L_t x d

        # Compute per-sample, per-expert NLL
        nll_per_sample = gaussian_nll_loss(
            mu_all, logvar_all, Z_t.unsqueeze(1), reduction="none"
        )  # B x K

        # Select appropriate expert based on fault type
        # fault_types: 0=normal, 1=valve1, 2=valve2, 3=other, 4=vibration, 5=unknown
        expert_indices = fault_types.clamp(0, self.experts.num_experts - 1)

        # Gather loss for assigned expert
        batch_indices = torch.arange(B, device=self.device)
        nll_assigned = nll_per_sample[batch_indices, expert_indices]  # B

        # Apply Hard Example Mining after warmup
        current_epoch = getattr(self, "_current_epoch", 0)
        use_hem = current_epoch >= self.hem_warmup_epochs

        if use_hem and self.hem_percentile > 0:
            # Select top-percentile hardest examples
            threshold = torch.quantile(nll_assigned, 1 - self.hem_percentile)
            hard_mask = nll_assigned >= threshold

            if hard_mask.sum() > 0:
                # Weight hard examples more
                weights = torch.ones_like(nll_assigned)
                weights[hard_mask] = 2.0  # Double weight for hard examples
                loss = (nll_assigned * weights).mean()
            else:
                loss = nll_assigned.mean()
        else:
            loss = nll_assigned.mean()

        # Compute metrics
        metrics = {
            "expert_loss": loss.item(),
            "nll_mean": nll_assigned.mean().item(),
            "nll_std": nll_assigned.std().item(),
        }

        # Per-expert usage stats
        for k in range(self.experts.num_experts):
            mask = expert_indices == k
            if mask.sum() > 0:
                metrics[f"expert{k}_nll"] = nll_per_sample[mask, k].mean().item()

        return loss, metrics

    def _train_epoch(
        self, train_loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.experts.train()

        total_loss = 0.0
        all_metrics: Dict[str, List[float]] = {}
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, batch in enumerate(pbar):
            windows = batch["window"].to(self.device)
            fault_types = batch["fault_type_id"].to(self.device)

            # Encode with frozen encoder
            with torch.no_grad():
                Z = self.encoder(windows)  # B x L x d

            # Split context and target
            L_c = 12
            Z_c = Z[:, :L_c, :]  # B x 12 x d
            Z_t = Z[:, L_c:, :]  # B x 4 x d

            # Compute losses
            self._current_epoch = epoch
            loss, batch_metrics = self._compute_expert_losses(Z_c, Z_t, fault_types)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.experts.parameters(), self.grad_clip)

            self.optimizer.step()

            # Accumulate
            total_loss += loss.item()
            for k, v in batch_metrics.items():
                if k not in all_metrics:
                    all_metrics[k] = []
                all_metrics[k].append(v)

            num_batches += 1

            if batch_idx % 10 == 0:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            self._trigger_callbacks("on_batch_end", batch_idx, {"loss": loss.item()})

        # Average metrics
        metrics = {"train_loss": total_loss / max(num_batches, 1)}
        for k, v in all_metrics.items():
            metrics[f"train_{k}"] = np.mean(v)

        return metrics

    @torch.no_grad()
    def _validate(
        self, val_loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        """Validate for one epoch."""
        self.experts.eval()

        total_loss = 0.0
        all_metrics: Dict[str, List[float]] = {}
        num_batches = 0

        for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            windows = batch["window"].to(self.device)
            fault_types = batch["fault_type_id"].to(self.device)

            # Encode
            Z = self.encoder(windows)
            L_c = 12
            Z_c = Z[:, :L_c, :]
            Z_t = Z[:, L_c:, :]

            # Compute losses
            loss, batch_metrics = self._compute_expert_losses(Z_c, Z_t, fault_types)

            total_loss += loss.item()
            for k, v in batch_metrics.items():
                if k not in all_metrics:
                    all_metrics[k] = []
                all_metrics[k].append(v)

            num_batches += 1

        metrics = {"val_loss": total_loss / max(num_batches, 1)}
        for k, v in all_metrics.items():
            metrics[f"val_{k}"] = np.mean(v)

        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_dir: Path,
    ) -> Dict[str, List[float]]:
        """Train the experts."""
        logger.info(f"Starting Phase 2 training for {epochs} epochs")
        logger.info(f"HEM warmup: {self.hem_warmup_epochs} epochs")
        logger.info(f"HEM percentile: {self.hem_percentile}")

        # Setup callbacks
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=self.config.get("patience", 10),
            mode="min",
        )
        self.add_callback(early_stopping)

        checkpoint = ModelCheckpoint(
            filepath=checkpoint_dir,
            monitor="val_loss",
            mode="min",
            save_top_k=3,
        )
        self.add_callback(checkpoint)

        lr_scheduler = LearningRateScheduler(
            optimizer=self.optimizer,
            schedule_type="warmup_cosine",
            warmup_epochs=self.config.get("warmup_epochs", 5),
            total_epochs=epochs,
            base_lr=self.config.get("lr", 1e-3),
            min_lr=1e-6,
        )
        self.add_callback(lr_scheduler)

        metrics_log = MetricsLogger(log_file=checkpoint_dir / "phase2_metrics.csv")
        self.add_callback(metrics_log)

        self._trigger_callbacks("on_train_begin")

        for epoch in range(epochs):
            self._trigger_callbacks("on_epoch_start", epoch)

            train_metrics = self._train_epoch(train_loader, epoch)
            val_metrics = self._validate(val_loader, epoch)

            logs = {**train_metrics, **val_metrics}

            # Save best state
            if early_stopping.best_value is not None:
                state = {
                    "experts": self.experts.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                }
                early_stopping.set_best_state(state)

            self._trigger_callbacks("on_epoch_end", epoch, logs)

            if early_stopping.stopped:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        self._trigger_callbacks("on_train_end")

        # Restore best weights
        if early_stopping.best_state is not None:
            self.experts.load_state_dict(early_stopping.best_state["experts"])
            logger.info("Restored best model weights")

        # Save final checkpoint
        final_ckpt = {
            "encoder": self.encoder.state_dict(),
            "experts": self.experts.state_dict(),
            "config": self.config,
            "epoch": epoch,
        }
        torch.save(final_ckpt, checkpoint_dir / "phase2_final.pt")
        logger.info(f"Saved final checkpoint to {checkpoint_dir / 'phase2_final.pt'}")

        return self.logs_history


def run_phase2(
    config_path: Path,
    encoder: CHARMJPAEncoder,
    train_dataset: SlidingWindowGenerator,
    val_dataset: SlidingWindowGenerator,
    output_dir: Path,
    seed: int = 42,
) -> MixtureOfSpecialists:
    """Run Phase 2 training pipeline.

    Args:
        config_path: Path to training config YAML.
        encoder: Pretrained JEPA encoder.
        train_dataset: Training windowed dataset.
        val_dataset: Validation windowed dataset.
        output_dir: Output directory.
        seed: Random seed.

    Returns:
        Trained MixtureOfSpecialists module.
    """
    set_all_seeds(seed)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    phase2_config = config.get("phase2", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize experts
    num_experts = phase2_config.get("num_experts", 6)
    latent_dim = phase2_config.get("latent_dim", 64)
    hidden_dim = phase2_config.get("hidden_dim", 128)
    lstm_layers = phase2_config.get("lstm_layers", 2)
    dropout = phase2_config.get("dropout", 0.2)

    experts = MixtureOfSpecialists(
        num_experts=num_experts,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
        dropout=dropout,
        context_length=12,
        target_length=4,
    )

    # Data loaders
    batch_size = phase2_config.get("batch_size", 64)
    num_workers = phase2_config.get("num_workers", 4)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # Trainer
    trainer = Phase2Trainer(
        encoder=encoder,
        experts=experts,
        config=phase2_config,
        device=device,
    )

    checkpoint_dir = output_dir / "phase2"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    epochs = phase2_config.get("epochs", 100)
    trainer.fit(train_loader, val_loader, epochs, checkpoint_dir)

    experts.eval()
    logger.info("Phase 2 training completed successfully")

    return experts
