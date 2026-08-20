"""Seeding utilities for reproducibility."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set all random seeds for reproducibility.
    
    This function sets seeds for Python's random module, NumPy,
    and PyTorch (both CPU and CUDA). It also configures PyTorch
    to use deterministic algorithms where possible.
    
    Args:
        seed: Random seed value (integer).
    
    Note:
        For full reproducibility, also set:
        - torch.backends.cudnn.deterministic = True
        - torch.backends.cudnn.benchmark = False
        These are set automatically by this function.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_rng(seed: int | None = None) -> np.random.Generator:
    """
    Create a NumPy random number generator with specified seed.
    
    Args:
        seed: Random seed. If None, uses default seeding.
    
    Returns:
        np.random.Generator: Seeded random number generator.
    """
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(seed)


def get_torch_rng(seed: int | None = None) -> torch.Generator:
    """
    Create a PyTorch random number generator with specified seed.
    
    Args:
        seed: Random seed. If None, uses default seeding.
    
    Returns:
        torch.Generator: Seeded random number generator.
    """
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    return gen
