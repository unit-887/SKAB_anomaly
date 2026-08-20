"""Per-file MAD normalization to prevent data leakage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PerFileNormalizer:
    """
    Per-file Median Absolute Deviation (MAD) normalization.
    
    CRITICAL: This normalizer computes statistics ONLY from the first
    portion of each file (assumed normal phase), NOT from the entire
    file or across files. This prevents data leakage and handles
    covariate shift between different experiments.
    
    Attributes:
        sensor_channels: List of sensor channel names to normalize.
        normal_fraction: Fraction of each file to use for statistics.
        epsilon: Small value to prevent division by zero.
    """
    
    def __init__(
        self,
        sensor_channels: list[str],
        normal_fraction: float = 0.5,
        epsilon: float = 1e-8,
    ):
        """
        Initialize the per-file normalizer.
        
        Args:
            sensor_channels: List of sensor channel names.
            normal_fraction: Fraction of each file to use for computing stats.
            epsilon: Small value to prevent division by zero.
        """
        self.sensor_channels = sensor_channels
        self.normal_fraction = normal_fraction
        self.epsilon = epsilon
        
        # Statistics will be computed per file
        self.stats_: dict[str, dict[str, np.ndarray]] = {}
        
        logger.info(
            f"Initialized PerFileNormalizer with {len(sensor_channels)} channels"
        )
    
    def _compute_mad_stats(
        self,
        data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute median and MAD for each channel.
        
        Args:
            data: Array of shape (n_timesteps, n_channels).
        
        Returns:
            tuple[np.ndarray, np.ndarray]: 
                median: Shape (n_channels,)
                mad: Shape (n_channels,)
        """
        # Median per channel
        median = np.median(data, axis=0)
        
        # MAD = median(|x - median(x)|)
        mad = np.median(np.abs(data - median), axis=0)
        
        return median, mad
    
    def fit(self, df: pd.DataFrame) -> PerFileNormalizer:
        """
        Fit normalizer on training data (compute per-file statistics).
        
        Args:
            df: Training DataFrame with file_id and sensor columns.
        
        Returns:
            PerFileNormalizer: Self for chaining.
        """
        self.stats_ = {}
        
        for file_id in df["file_id"].unique():
            file_mask = df["file_id"] == file_id
            file_data = df.loc[file_mask, self.sensor_channels].values
            
            n_timesteps = len(file_data)
            n_normal = int(np.round(n_timesteps * self.normal_fraction))
            
            if n_normal < 2:
                logger.warning(
                    f"File {file_id} has only {n_timesteps} timesteps, "
                    f"using all for statistics"
                )
                normal_data = file_data
            else:
                # Use only first portion (assumed normal)
                normal_data = file_data[:n_normal]
            
            median, mad = self._compute_mad_stats(normal_data)
            
            self.stats_[file_id] = {
                "median": median,
                "mad": mad,
            }
        
        logger.info(f"Fitted normalizer on {len(self.stats_)} files")
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply per-file MAD normalization.
        
        Args:
            df: DataFrame with file_id and sensor columns.
        
        Returns:
            pd.DataFrame: DataFrame with normalized sensor columns.
        
        Raises:
            ValueError: If file_id not found in fitted statistics.
        """
        df_norm = df.copy()
        
        for file_id in df["file_id"].unique():
            file_mask = df["file_id"] == file_id
            
            if file_id not in self.stats_:
                # File not seen during fitting - use global fallback
                logger.warning(
                    f"File {file_id} not in fitted statistics, "
                    f"using column-wise median/MAD from training"
                )
                # Compute fallback from all training stats
                all_medians = np.array(
                    [self.stats_[f]["median"] for f in self.stats_]
                )
                all_mads = np.array(
                    [self.stats_[f]["mad"] for f in self.stats_]
                )
                median = np.median(all_medians, axis=0)
                mad = np.median(all_mads, axis=0)
            else:
                median = self.stats_[file_id]["median"]
                mad = self.stats_[file_id]["mad"]
            
            # Normalize: (x - median) / max(MAD, epsilon)
            file_data = df.loc[file_mask, self.sensor_channels].values
            mad_safe = np.maximum(mad, self.epsilon)
            normalized = (file_data - median) / mad_safe
            
            df_norm.loc[file_mask, self.sensor_channels] = normalized
        
        return df_norm
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: Training DataFrame.
        
        Returns:
            pd.DataFrame: Normalized DataFrame.
        """
        self.fit(df)
        return self.transform(df)
    
    def get_stats(self, file_id: str) -> dict[str, np.ndarray]:
        """
        Get normalization statistics for a specific file.
        
        Args:
            file_id: File identifier.
        
        Returns:
            dict[str, np.ndarray]: Dictionary with 'median' and 'mad' arrays.
        """
        if file_id not in self.stats_:
            raise ValueError(f"File {file_id} not in fitted statistics")
        return self.stats_[file_id]
    
    def save(self, path: Path) -> None:
        """
        Save normalization statistics to file.
        
        Args:
            path: Path to save statistics (numpy .npz format).
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert to serializable format
        save_dict = {}
        for file_id, stats in self.stats_.items():
            save_dict[f"{file_id}_median"] = stats["median"]
            save_dict[f"{file_id}_mad"] = stats["mad"]
        
        np.savez(path, **save_dict)
        logger.info(f"Saved normalizer stats to {path}")
    
    def load(self, path: Path) -> PerFileNormalizer:
        """
        Load normalization statistics from file.
        
        Args:
            path: Path to saved statistics (.npz file).
        
        Returns:
            PerFileNormalizer: Self for chaining.
        """
        data = np.load(path)
        
        self.stats_ = {}
        for key in data.files:
            if key.endswith("_median"):
                file_id = key.replace("_median", "")
                mad_key = f"{file_id}_mad"
                self.stats_[file_id] = {
                    "median": data[key],
                    "mad": data[mad_key],
                }
        
        logger.info(f"Loaded normalizer stats from {path}")
        return self


def mad_normalize(
    df: pd.DataFrame,
    sensor_channels: list[str],
    normal_fraction: float = 0.5,
    epsilon: float = 1e-8,
    fit_path: Optional[Path] = None,
    save_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, PerFileNormalizer]:
    """
    Convenience function for MAD normalization.
    
    Args:
        df: Input DataFrame.
        sensor_channels: List of sensor channel names.
        normal_fraction: Fraction of each file for statistics.
        epsilon: Small value for numerical stability.
        fit_path: Optional path to load pre-fitted normalizer.
        save_path: Optional path to save fitted normalizer.
    
    Returns:
        tuple[pd.DataFrame, PerFileNormalizer]: 
            Normalized DataFrame and normalizer instance.
    """
    normalizer = PerFileNormalizer(
        sensor_channels=sensor_channels,
        normal_fraction=normal_fraction,
        epsilon=epsilon,
    )
    
    if fit_path is not None and fit_path.exists():
        normalizer.load(fit_path)
        df_norm = normalizer.transform(df)
    else:
        df_norm = normalizer.fit_transform(df)
        
        if save_path is not None:
            normalizer.save(save_path)
    
    return df_norm, normalizer
