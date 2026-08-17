"""Phase 1: JEPA Encoder Pretraining.

Trains the CHARM-JEPA encoder with predictive objective using EMA target encoder.
Implements VICReg/Barlow Twins collapse prevention.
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

from src.data.windowing import WindowedDataset
from src.models.encoder import CHARMJEPAEncoder
from src.models.jepa import JEPAPredictor, EMATargetEncoder
from src.training.losses import jepa_loss_fn, vicreg_loss_fn, barlow_twins_loss_fn
from src.training.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LearningRateScheduler,
    MetricsLogger,
)
from src.utils.seeding import set_all_seeds

logger = logging.getLogger(__name__)


class Phase1Trainer:
    """Trainer for Phase 1: JEPA Encoder Pretraining.

    This phase trains the temporal encoder to predict masked future latents
    from context using a self-supervised objective.

    Attributes:
        encoder: CHARM-JEPA encoder module.
        predictor: Prediction head module.
        target_encoder: EMA target encoder (frozen).
        config: Training configuration dictionary.
        device: Training device (cuda/cpu).
    """

    def __init__(
        self,
        encoder: CHARMJEPAEncoder,
        predictor: JEPAPredictor,
        config: Dict[str, Any],
        device: torch.device,
    ) -> None:
        """Initialize Phase 1 trainer.

        Args:
            encoder: CHARM-JEPA encoder.
            predictor: JEPA prediction head.
            config: Training configuration.
            device: Training device.
        """
        self.encoder = encoder.to(device)
        self.predictor = predictor.to(device)
        self.config = config
        self.device = device

        # Initialize EMA target encoder
        self.target_encoder = EMATargetEncoder(
            encoder=self.encoder,
            decay=config.get("ema_decay", 0.999),
            device=device,
        )

        # Optimizer for encoder + predictor
        params = list(self.encoder.parameters()) + list(self.predictor.parameters())
        self.optimizer = torch.optim.AdamW(
            params,
            lr=config.get("lr", 3e-4),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        # Gradient clipping
        self.grad_clip = config.get("grad_clip", 1.0)

        # Loss weights
        self.lambda_var = config.get("lambda_var", 1.0)
        self.lambda_cov = config.get("lambda_cov", 0.01)
        self.collapse_method = config.get("collapse_method", "vicreg")  # or "barlow"

        # Training state
        self.callbacks: List[Callback] = []
        self.logs_history: Dict[str, List[float]] = {}

    def add_callback(self, callback: Callback) -> None:
        """Add training callback.

        Args:
            callback: Callback instance to add.
        """
        self.callbacks.append(callback)

    def _trigger_callbacks(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Trigger callback method.

        Args:
            method: Callback method name.
            *args: Positional arguments.
            **kwargs: Keyword arguments.
        """
        for callback in self.callbacks:
            getattr(callback, method)(*args, **kwargs)

    def _train_epoch(
        self, train_loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader.
            epoch: Current epoch number.

        Returns:
            Dictionary of epoch metrics.
        """
        self.encoder.train()
        self.predictor.train()

        total_loss = 0.0
        total_pred_loss = 0.0
        total_var_loss = 0.0
        total_cov_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            windows = batch["window"].to(self.device)  # B x T x F
            labels = batch["label_point"].to(self.device)

            # Split into context and target
            # Context: first 48 timesteps, Target: last 16 timesteps
            X_c = windows[:, :48, :]  # B x 48 x F
            X_t = windows[:, 48:, :]  # B x 16 x F

            # Forward pass through encoder
            Z_c = self.encoder(X_c)  # B x 12 x d
            Z_t = self.encoder(X_t)  # B x 4 x d

            # Get target latent from EMA encoder (no gradients)
            with torch.no_grad():
                Z_t_target = self.target_encoder.encode(X_t)  # B x 4 x d

            # Predict target from context
            Z_t_pred = self.predictor(Z_c)  # B x 4 x d

            # Compute JEPA prediction loss
            pred_loss = jepa_loss_fn(Z_t_pred, Z_t_target)

            # Compute collapse prevention loss
            if self.collapse_method == "vicreg":
                collapse_loss = vicreg_loss_fn(
                    Z_t_pred, Z_t_target,
                    lambda_var=self.lambda_var,
                    lambda_cov=self.lambda_cov,
                )
            else:  # barlow twins
                collapse_loss = barlow_twins_loss_fn(
                    Z_t_pred, Z_t_target,
                    lambda_off=self.lambda_cov,
                )

            # Total loss
            loss = pred_loss + collapse_loss

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.predictor.parameters()),
                self.grad_clip,
            )

            self.optimizer.step()

            # Update EMA target encoder
            self.target_encoder.update()

            # Accumulate metrics
            total_loss += loss.item()
            total_pred_loss += pred_loss.item()
            total_var_loss += collapse_loss.item() if self.collapse_method == "vicreg" else 0
            total_cov_loss += 0  # Included in collapse loss
            num_batches += 1

            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "pred": f"{pred_loss.item():.4f}",
                })

            self._trigger_callbacks("on_batch_end", batch_idx, {"loss": loss.item()})

        # Compute epoch averages
        metrics = {
            "train_loss": total_loss / max(num_batches, 1),
            "train_pred_loss": total_pred_loss / max(num_batches, 1),
            "train_collapse_loss": total_var_loss / max(num_batches, 1),
        }

        return metrics

    @torch.no_grad()
    def _validate(
        self, val_loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        """Validate for one epoch.

        Args:
            val_loader: Validation data loader.
            epoch: Current epoch number.

        Returns:
            Dictionary of validation metrics.
        """
        self.encoder.eval()
        self.predictor.eval()

        total_loss = 0.0
        total_pred_loss = 0.0
        num_batches = 0

        for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            windows = batch["window"].to(self.device)
            X_c = windows[:, :48, :]
            X_t = windows[:, 48:, :]

            # Encode
            Z_c = self.encoder(X_c)
            Z_t = self.encoder(X_t)

            # Target from EMA encoder
            Z_t_target = self.target_encoder.encode(X_t)

            # Predict
            Z_t_pred = self.predictor(Z_c)

            # Losses
            pred_loss = jepa_loss_fn(Z_t_pred, Z_t_target)

            if self.collapse_method == "vicreg":
                collapse_loss = vicreg_loss_fn(Z_t_pred, Z_t_target)
            else:
                collapse_loss = barlow_twins_loss_fn(Z_t_pred, Z_t_target)

            loss = pred_loss + collapse_loss

            total_loss += loss.item()
            total_pred_loss += pred_loss.item()
            num_batches += 1

        metrics = {
            "val_loss": total_loss / max(num_batches, 1),
            "val_pred_loss": total_pred_loss / max(num_batches, 1),
        }

        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_dir: Path,
    ) -> Dict[str, List[float]]:
        """Train the JEPA encoder.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            epochs: Number of training epochs.
            checkpoint_dir: Directory to save checkpoints.

        Returns:
            Training history dictionary.
        """
        logger.info(f"Starting Phase 1 training for {epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Optimizer: AdamW(lr={self.config.get('lr', 3e-4)})")

        # Setup callbacks
        early_stopping = EarlyStopping(
            monitor="val_pred_loss",
            patience=self.config.get("patience", 10),
            mode="min",
            restore_best_weights=True,
        )
        self.add_callback(early_stopping)

        checkpoint = ModelCheckpoint(
            filepath=checkpoint_dir,
            monitor="val_pred_loss",
            mode="min",
            save_top_k=3,
        )
        self.add_callback(checkpoint)

        lr_scheduler = LearningRateScheduler(
            optimizer=self.optimizer,
            schedule_type="warmup_cosine",
            warmup_epochs=self.config.get("warmup_epochs", 5),
            total_epochs=epochs,
            base_lr=self.config.get("lr", 3e-4),
            min_lr=self.config.get("min_lr", 1e-6),
        )
        self.add_callback(lr_scheduler)

        metrics_log = MetricsLogger(log_file=checkpoint_dir / "phase1_metrics.csv")
        self.add_callback(metrics_log)

        # Trigger train begin
        self._trigger_callbacks("on_train_begin")

        # Training loop
        for epoch in range(epochs):
            self._trigger_callbacks("on_epoch_start", epoch)

            # Train
            train_metrics = self._train_epoch(train_loader, epoch)

            # Validate
            val_metrics = self._validate(val_loader, epoch)

            # Combine metrics
            logs = {**train_metrics, **val_metrics}

            # Save best state for early stopping
            if early_stopping.best_value is not None:
                state = {
                    "encoder": self.encoder.state_dict(),
                    "predictor": self.predictor.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                }
                early_stopping.set_best_state(state)

            # Check early stopping
            self._trigger_callbacks("on_epoch_end", epoch, logs)

            if early_stopping.stopped:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Trigger train end
        self._trigger_callbacks("on_train_end")

        # Load best weights
        if early_stopping.best_state is not None:
            self.encoder.load_state_dict(early_stopping.best_state["encoder"])
            self.predictor.load_state_dict(early_stopping.best_state["predictor"])
            logger.info("Restored best model weights")

        # Save final checkpoint
        final_ckpt = {
            "encoder": self.encoder.state_dict(),
            "predictor": self.predictor.state_dict(),
            "config": self.config,
            "epoch": epoch,
        }
        torch.save(final_ckpt, checkpoint_dir / "phase1_final.pt")
        logger.info(f"Saved final checkpoint to {checkpoint_dir / 'phase1_final.pt'}")

        return self.logs_history


def run_phase1(
    config_path: Path,
    train_dataset: WindowedDataset,
    val_dataset: WindowedDataset,
    output_dir: Path,
    seed: int = 42,
) -> Tuple[CHARMJEPAEncoder, JEPAPredictor]:
    """Run Phase 1 training pipeline.

    Args:
        config_path: Path to training configuration YAML.
        train_dataset: Training windowed dataset.
        val_dataset: Validation windowed dataset.
        output_dir: Output directory for checkpoints.
        seed: Random seed.

    Returns:
        Trained encoder and predictor modules.
    """
    # Set seeds
    set_all_seeds(seed)

    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    phase1_config = config.get("phase1", {})

    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize models
    encoder = CHARMJEPAEncoder(
        input_channels=8,
        hidden_dim=phase1_config.get("hidden_dim", 64),
        latent_dim=phase1_config.get("latent_dim", 64),
        latent_length=phase1_config.get("latent_length", 16),
    )

    predictor = JEPAPredictor(
        context_length=12,
        target_length=4,
        latent_dim=phase1_config.get("latent_dim", 64),
        hidden_dim=phase1_config.get("predictor_hidden", 256),
    )

    # Create data loaders
    batch_size = phase1_config.get("batch_size", 64)
    num_workers = phase1_config.get("num_workers", 4)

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

    # Initialize trainer
    trainer = Phase1Trainer(
        encoder=encoder,
        predictor=predictor,
        config=phase1_config,
        device=device,
    )

    # Create checkpoint directory
    checkpoint_dir = output_dir / "phase1"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Train
    epochs = phase1_config.get("epochs", 100)
    trainer.fit(train_loader, val_loader, epochs, checkpoint_dir)

    # Set encoder to eval mode
    encoder.eval()
    predictor.eval()

    logger.info("Phase 1 training completed successfully")

    return encoder, predictor
