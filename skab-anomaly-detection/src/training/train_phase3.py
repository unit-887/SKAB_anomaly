"""Phase 3: Hierarchical Memory Router Training.

Trains the router module with Gumbel-Softmax routing, focal loss,
and load balancing. Encoder and experts are frozen.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.windowing import SlidingWindowGenerator
from src.models.encoder import CHARMJPAEncoder
from src.models.experts import MixtureOfSpecialists
from src.models.router import HierarchicalMemoryRouter
from src.training.losses import focal_loss
from src.training.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LearningRateScheduler,
    MetricsLogger,
    GumbelAnnealing,
)
from src.utils.seeding import set_seed as set_all_seeds

logger = logging.getLogger(__name__)


class Phase3Trainer:
    """Trainer for Phase 3: Router Training."""

    def __init__(
        self,
        encoder: CHARMJPAEncoder,
        experts: MixtureOfSpecialists,
        router: HierarchicalMemoryRouter,
        config: Dict[str, Any],
        device: torch.device,
    ) -> None:
        """Initialize Phase 3 trainer."""
        self.encoder = encoder.to(device)
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.experts = experts.to(device)
        self.experts.eval()
        for param in self.experts.parameters():
            param.requires_grad = False

        self.router = router.to(device)
        self.router.train()

        self.config = config
        self.device = device

        # Optimizer for router only
        self.optimizer = torch.optim.AdamW(
            self.router.parameters(),
            lr=config.get("lr", 5e-4),
            weight_decay=config.get("weight_decay", 1e-4),
        )

        # Loss weights
        self.lambda_macro = config.get("lambda_macro", 1.0)
        self.lambda_expert = config.get("lambda_expert", 1.0)
        self.lambda_balance = config.get("lambda_balance", 0.01)

        # Focal loss params
        self.focal_alpha = config.get("focal_alpha", 0.25)
        self.focal_gamma = config.get("focal_gamma", 2.0)

        # Gradient clipping
        self.grad_clip = config.get("grad_clip", 1.0)

        # Top-K active experts
        self.top_k = config.get("top_k", 2)

        self.callbacks: List[Callback] = []

    def add_callback(self, callback: Callback) -> None:
        """Add callback."""
        self.callbacks.append(callback)

    def _trigger_callbacks(self, method: str, *args, **kwargs) -> None:
        """Trigger callbacks."""
        for cb in self.callbacks:
            getattr(cb, method)(*args, **kwargs)

    def _compute_router_loss(
        self,
        Z: torch.Tensor,
        macro_labels: torch.Tensor,
        expert_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute router loss with load balancing."""
        B = Z.shape[0]

        # Forward through router
        macro_logits, expert_logits, uncertainty = self.router(Z)

        # Macro classification loss (CE)
        macro_loss = torch.nn.functional.cross_entropy(macro_logits, macro_labels)

        # Expert selection loss (Focal Loss)
        expert_probs = torch.softmax(expert_logits, dim=-1)
        
        # One-hot encode expert labels
        expert_onehot = torch.zeros_like(expert_probs)
        expert_onehot.scatter_(1, expert_labels.unsqueeze(1), 1)

        # Focal loss
        expert_loss = focal_loss(
            expert_probs, expert_onehot,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
        )

        # Load balancing loss
        # π = softmax(logits)
        pi = torch.softmax(expert_logits, dim=-1)  # B x K

        # f_k = fraction of samples where expert k is in top-K
        topk_indices = torch.topk(pi, self.top_k, dim=-1).indices  # B x K_active
        expert_counts = torch.zeros(self.router.num_experts, device=self.device)
        expert_counts.scatter_add_(
            0, topk_indices.flatten(),
            torch.ones(B * self.top_k, device=self.device)
        )
        f = expert_counts / (B * self.top_k)  # K

        # P_k = average routing probability
        P = pi.mean(dim=0)  # K

        # L_balance = K * sum(f_k * P_k)
        K = self.router.num_experts
        balance_loss = K * (f * P).sum()

        # Total loss
        total_loss = (
            self.lambda_macro * macro_loss +
            self.lambda_expert * expert_loss +
            self.lambda_balance * balance_loss
        )

        metrics = {
            "total_loss": total_loss.item(),
            "macro_loss": macro_loss.item(),
            "expert_loss": expert_loss.item(),
            "balance_loss": balance_loss.item(),
            "load_balance_factor": (f * P).sum().item(),
        }

        # Per-expert routing stats
        for k in range(self.router.num_experts):
            metrics[f"expert{k}_prob"] = P[k].item()
            metrics[f"expert{k}_fraction"] = f[k].item()

        return total_loss, metrics

    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train one epoch."""
        self.router.train()

        total_loss = 0.0
        all_metrics: Dict[str, List[float]] = {}
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")

        for batch_idx, batch in enumerate(pbar):
            windows = batch["window"].to(self.device)
            macro_labels = batch["macro_class"].to(self.device)
            expert_labels = batch["fault_type_id"].to(self.device)

            # Encode (frozen)
            with torch.no_grad():
                Z = self.encoder(windows)

            # Compute loss
            loss, batch_metrics = self._compute_router_loss(Z, macro_labels, expert_labels)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.router.parameters(), self.grad_clip)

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
    def _validate(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate one epoch."""
        self.router.eval()

        total_loss = 0.0
        all_metrics: Dict[str, List[float]] = {}
        num_batches = 0

        for batch in tqdm(val_loader, desc=f"Epoch {epoch} [Val]"):
            windows = batch["window"].to(self.device)
            macro_labels = batch["macro_class"].to(self.device)
            expert_labels = batch["fault_type_id"].to(self.device)

            Z = self.encoder(windows)

            loss, batch_metrics = self._compute_router_loss(Z, macro_labels, expert_labels)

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
        """Train router."""
        logger.info(f"Starting Phase 3 training for {epochs} epochs")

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
            base_lr=self.config.get("lr", 5e-4),
            min_lr=1e-6,
        )
        self.add_callback(lr_scheduler)

        gumbel_anneal = GumbelAnnealing(
            router=self.router,
            initial_tau=self.config.get("gumbel_tau_init", 1.0),
            final_tau=self.config.get("gumbel_tau_final", 0.1),
            anneal_epochs=self.config.get("gumbel_anneal_epochs", 50),
        )
        self.add_callback(gumbel_anneal)

        metrics_log = MetricsLogger(log_file=checkpoint_dir / "phase3_metrics.csv")
        self.add_callback(metrics_log)

        self._trigger_callbacks("on_train_begin")

        for epoch in range(epochs):
            self._trigger_callbacks("on_epoch_start", epoch)

            train_metrics = self._train_epoch(train_loader, epoch)
            val_metrics = self._validate(val_loader, epoch)

            logs = {**train_metrics, **val_metrics}

            if early_stopping.best_value is not None:
                state = {
                    "router": self.router.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                }
                early_stopping.set_best_state(state)

            self._trigger_callbacks("on_epoch_end", epoch, logs)

            if early_stopping.stopped:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        self._trigger_callbacks("on_train_end")

        if early_stopping.best_state is not None:
            self.router.load_state_dict(early_stopping.best_state["router"])
            logger.info("Restored best model weights")

        final_ckpt = {
            "encoder": self.encoder.state_dict(),
            "experts": self.experts.state_dict(),
            "router": self.router.state_dict(),
            "config": self.config,
            "epoch": epoch,
        }
        torch.save(final_ckpt, checkpoint_dir / "phase3_final.pt")
        logger.info(f"Saved final checkpoint to {checkpoint_dir / 'phase3_final.pt'}")

        return {}


def run_phase3(
    config_path: Path,
    encoder: CHARMJPAEncoder,
    experts: MixtureOfSpecialists,
    train_dataset: SlidingWindowGenerator,
    val_dataset: SlidingWindowGenerator,
    output_dir: Path,
    seed: int = 42,
) -> HierarchicalMemoryRouter:
    """Run Phase 3 training."""
    set_all_seeds(seed)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    phase3_config = config.get("phase3", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize router
    router = HierarchicalMemoryRouter(
        latent_dim=phase3_config.get("latent_dim", 64),
        hidden_dim=phase3_config.get("hidden_dim", 128),
        num_macros=phase3_config.get("num_macros", 4),
        num_experts=phase3_config.get("num_experts", 6),
    )

    # Data loaders
    batch_size = phase3_config.get("batch_size", 64)
    num_workers = phase3_config.get("num_workers", 4)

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
    trainer = Phase3Trainer(
        encoder=encoder,
        experts=experts,
        router=router,
        config=phase3_config,
        device=device,
    )

    checkpoint_dir = output_dir / "phase3"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    epochs = phase3_config.get("epochs", 100)
    trainer.fit(train_loader, val_loader, epochs, checkpoint_dir)

    router.eval()
    logger.info("Phase 3 training completed successfully")

    return router
