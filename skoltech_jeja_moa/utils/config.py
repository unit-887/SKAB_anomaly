"""Configuration and Hyperparameters for SKAB JEPA-MoA."""

import torch
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""
    
    # Input/Output
    input_dim: int = 6  # Number of sensor channels in SKAB
    
    # JEPA Encoder
    latent_dim: int = 256
    encoder_num_heads: int = 8
    encoder_num_layers: int = 4
    encoder_ff_dim: int = 1024
    encoder_dropout: float = 0.1
    ema_decay: float = 0.996
    mask_ratio: float = 0.25
    
    # MoA Experts
    num_experts: int = 4
    expert_hidden_dim: int = 64
    expert_num_layers: int = 2
    expert_dropout: float = 0.1
    
    # Router
    router_hidden_dim: int = 128
    router_num_layers: int = 2
    router_top_k: int = 2
    gumbel_temperature: float = 1.0
    gumbel_anneal_rate: float = 0.0001
    
    # HEM
    hem_percentile: float = 20.0
    
    # Uncertainty
    uncertainty_scale: float = 0.3
    num_mc_samples: int = 10


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    
    # Sliding window
    window_size: int = 100
    stride: int = 10
    
    # Splits
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    
    # Batch size
    batch_size: int = 32
    num_workers: int = 4
    
    # Normalization
    use_mad_normalization: bool = True
    mad_epsilon: float = 1e-8


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # Learning rates per phase
    encoder_lr: float = 1e-4
    expert_lr: float = 1e-3
    router_lr: float = 1e-3
    
    # Regularization
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    
    # Epochs per phase
    encoder_epochs: int = 50
    expert_epochs: int = 30
    router_epochs: int = 20
    
    # Device
    device: str = 'auto'  # 'cuda', 'cpu', 'mps', or 'auto'
    
    # Checkpointing
    save_dir: str = './checkpoints'
    save_every: int = 10


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    
    # Metrics
    compute_nab: bool = True
    nab_window_before: int = 0
    nab_window_after: int = 10
    
    # Threshold search
    threshold_search_steps: int = 100
    threshold_metric: str = 'f1'


@dataclass
class Config:
    """Master configuration combining all sub-configs."""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    
    # Random seed
    seed: int = 42
    
    # Project paths
    data_dir: str = './data/skab'
    checkpoint_dir: str = './checkpoints'
    log_dir: str = './logs'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'model': vars(self.model),
            'data': vars(self.data),
            'training': vars(self.training),
            'evaluation': vars(self.evaluation),
            'seed': self.seed,
            'data_dir': self.data_dir,
            'checkpoint_dir': self.checkpoint_dir,
            'log_dir': self.log_dir
        }


def get_device(device_str: str = 'auto') -> torch.device:
    """
    Get appropriate compute device based on availability.
    
    Args:
        device_str: Device specification ('auto', 'cuda', 'cpu', 'mps').
    
    Returns:
        torch.device object.
    """
    if device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            print("Using Apple MPS")
        else:
            device = torch.device('cpu')
            print("Using CPU")
    elif device_str == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        device = torch.device('cuda')
    elif device_str == 'mps':
        if not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_available():
            raise RuntimeError("MPS not available")
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    
    return device


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import numpy as np
    import random
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEFAULT_CONFIG = Config()

if __name__ == '__main__':
    print("SKAB JEPA-MoA Configuration")
    print("=" * 60)
    
    config = DEFAULT_CONFIG
    
    print("\nModel Configuration:")
    for key, value in vars(config.model).items():
        print(f"  {key}: {value}")
    
    print("\nData Configuration:")
    for key, value in vars(config.data).items():
        print(f"  {key}: {value}")
    
    print("\nTraining Configuration:")
    for key, value in vars(config.training).items():
        print(f"  {key}: {value}")
    
    print("\nDevice Setup:")
    device = get_device(config.training.device)
    print(f"  Selected device: {device}")
    
    print("\n" + "=" * 60)
