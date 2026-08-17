"""Configuration schemas for SKAB Anomaly Detection pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    """Configuration for data loading and preprocessing."""

    raw_dir: Path = Field(default=Path("data/raw"))
    processed_dir: Path = Field(default=Path("data/processed"))
    manifests_dir: Path = Field(default=Path("data/manifests"))
    
    # Sensor channels
    sensor_channels: list[str] = Field(
        default=[
            "Accelerometer1RMS",
            "Accelerometer2RMS",
            "Current",
            "Pressure",
            "Temperature",
            "Thermocouple",
            "Voltage",
            "VolumeFlowRateRMS",
        ]
    )
    
    # Column name aliases for compatibility
    column_aliases: dict[str, str] = Field(
        default={"RateRMS": "VolumeFlowRateRMS"}
    )
    
    # Windowing parameters
    window_size: int = Field(default=64, ge=16)
    stride: int = Field(default=1, ge=1)
    
    # Split ratios (must sum to 1.0)
    train_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    
    # Normalization
    normal_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    mad_epsilon: float = Field(default=1e-8, gt=0.0)
    
    # Random seed for reproducibility
    seed: int = Field(default=42)
    
    @field_validator("train_ratio", "val_ratio", "test_ratio")
    @classmethod
    def validate_ratios(cls, v: float) -> float:
        if not (0.0 < v < 1.0):
            raise ValueError("Ratios must be between 0 and 1")
        return v
    
    def validate_split_sum(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


class ModelConfig(BaseModel):
    """Configuration for model architecture."""

    # Latent dimensions
    latent_dim: int = Field(default=64, ge=32)
    latent_length: int = Field(default=16, ge=8)
    
    # Encoder configuration
    encoder_hidden: int = Field(default=64, ge=32)
    encoder_layers: int = Field(default=4, ge=2)
    
    # JEPA configuration
    jepa_context_length: int = Field(default=12, ge=4)
    jepa_target_length: int = Field(default=4, ge=2)
    ema_decay: float = Field(default=0.999, gt=0.0, lt=1.0)
    
    # Expert configuration
    num_experts: int = Field(default=6, ge=2)
    expert_hidden: int = Field(default=128, ge=64)
    expert_lstm_layers: int = Field(default=2, ge=1)
    expert_dropout: float = Field(default=0.2, ge=0.0, le=0.5)
    top_k_experts: int = Field(default=2, ge=1)
    logvar_min: float = Field(default=-5.0)
    logvar_max: float = Field(default=5.0)
    
    # Router configuration
    router_hidden: int = Field(default=128, ge=64)
    router_gru_layers: int = Field(default=1, ge=1)
    num_macro_classes: int = Field(default=4, ge=2)
    gumbel_tau_init: float = Field(default=1.0, gt=0.0)
    gumbel_tau_final: float = Field(default=0.1, gt=0.0)
    gumbel_tau_anneal_epochs: int = Field(default=50, ge=1)
    
    # Loss weights
    lambda_var: float = Field(default=1.0, ge=0.0)
    lambda_cov: float = Field(default=0.01, ge=0.0)
    lambda_balance: float = Field(default=0.01, ge=0.0)
    focal_gamma: float = Field(default=2.0, ge=0.0)
    
    # VICReg / Barlow Twins
    vicreg_lambda_var: float = Field(default=1.0, ge=0.0)
    vicreg_lambda_cov: float = Field(default=0.01, ge=0.0)
    barlow_lambda_off: float = Field(default=0.01, ge=0.0)
    
    # Number of sensor channels (fixed for SKAB)
    num_channels: int = Field(default=8)


class TrainingConfig(BaseModel):
    """Configuration for training pipeline."""

    # Batch size
    batch_size: int = Field(default=64, ge=8)
    
    # Optimizer
    optimizer: str = Field(default="AdamW")
    weight_decay: float = Field(default=1e-4, ge=0.0)
    grad_clip: float = Field(default=1.0, ge=0.0)
    
    # Learning rates per phase
    phase1_lr: float = Field(default=3e-4, gt=0.0)
    phase2_lr: float = Field(default=1e-3, gt=0.0)
    phase3_lr: float = Field(default=5e-4, gt=0.0)
    
    # Scheduler
    warmup_epochs: int = Field(default=5, ge=0)
    max_epochs_phase1: int = Field(default=100, ge=1)
    max_epochs_phase2: int = Field(default=100, ge=1)
    max_epochs_phase3: int = Field(default=50, ge=1)
    
    # Early stopping
    early_stop_patience: int = Field(default=10, ge=1)
    
    # HEM (Hard Example Mining)
    hem_percentile: float = Field(default=0.25, gt=0.0, le=0.5)
    hem_warmup_epochs: int = Field(default=5, ge=0)
    
    # Device
    device: str = Field(default="auto")  # auto, cuda, cpu
    
    # Checkpointing
    checkpoint_dir: Path = Field(default=Path("outputs/checkpoints"))
    save_every: int = Field(default=10, ge=1)
    
    # Logging
    log_dir: Path = Field(default=Path("logs"))
    log_every: int = Field(default=10, ge=1)


class EvaluationConfig(BaseModel):
    """Configuration for evaluation metrics and thresholding."""

    # Threshold calibration
    ewma_alpha: float = Field(default=0.9, gt=0.0, lt=1.0)
    ewma_z: float = Field(default=3.0, gt=0.0)
    hysteresis_raise: int = Field(default=3, ge=1)
    hysteresis_clear: int = Field(default=5, ge=1)
    
    # Anomaly score weights (to be calibrated in Phase 4)
    beta_normal_nll: float = Field(default=1.0)
    beta_fault_evidence: float = Field(default=1.0)
    beta_router_fault: float = Field(default=1.0)
    beta_uncertainty: float = Field(default=1.0)
    beta_mahalanobis: float = Field(default=1.0)
    beta_transition: float = Field(default=1.0)
    
    # Bootstrap confidence intervals
    bootstrap_iterations: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    
    # NAB scoring parameters
    nab_tp_weight: float = Field(default=1.0)
    nab_fp_weight: float = Field(default=1.0)
    nab_fn_weight: float = Field(default=1.0)
    
    # Output directory
    output_dir: Path = Field(default=Path("outputs/evaluation"))


class Config(BaseModel):
    """Master configuration container."""

    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    
    @classmethod
    def from_yaml(cls, path: Path) -> Config:
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, path: Path) -> None:
        """Save configuration to YAML file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)


def load_config(config_path: Optional[Path] = None) -> Config:
    """Load configuration from file or return defaults."""
    if config_path is not None and config_path.exists():
        return Config.from_yaml(config_path)
    return Config()
