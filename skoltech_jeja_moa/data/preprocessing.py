"""
Per-File Robust Normalization (Anti-Setpoint Shift) for SKAB Dataset.

This module implements Median Absolute Deviation (MAD) normalization computed
strictly on the first 50% of each individual SKAB file to prevent data leakage
from fault periods into the normal baseline estimation.

Mathematical Formulation:
    median = median(x[0:T/2])
    MAD = median(|x[0:T/2] - median|)
    x_norm = (x - median) / (MAD + epsilon)

Constraints:
    - NO global StandardScaler across files
    - Baseline computed ONLY on first 50% (normal operating phase)
    - Per-file isolation to handle setpoint shifts between experiments
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class PerFileMADNormalizer:
    """
    Per-File Median Absolute Deviation (MAD) Normalizer.
    
    Computes robust statistics (median, MAD) exclusively on the first 50% 
    of each SKAB time-series file, representing the normal operating phase.
    This prevents contamination from fault periods and handles setpoint shifts
    between different experimental runs.
    
    Attributes:
        epsilon (float): Small constant to prevent division by zero.
        stats_cache (Dict[str, Dict[str, np.ndarray]]): Cached statistics per file.
    """
    
    def __init__(self, epsilon: float = 1e-8) -> None:
        """
        Initialize the MAD normalizer.
        
        Args:
            epsilon: Small constant for numerical stability in division.
        """
        self.epsilon: float = epsilon
        self.stats_cache: Dict[str, Dict[str, np.ndarray]] = {}
    
    def _compute_mad_stats(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute median and MAD from the first 50% of the data.
        
        Args:
            data: Time-series data of shape (T, C) where T is time steps,
                  C is channels/features.
        
        Returns:
            Tuple containing:
                - median: Shape (C,)
                - mad: Shape (C,)
        """
        T: int = data.shape[0]
        half_point: int = T // 2
        
        # Extract first 50% (normal operating phase)
        normal_phase: np.ndarray = data[:half_point, :]
        
        # Compute median along time axis
        median: np.ndarray = np.median(normal_phase, axis=0)
        
        # Compute MAD: median(|x - median|)
        deviations: np.ndarray = np.abs(normal_phase - median)
        mad: np.ndarray = np.median(deviations, axis=0)
        
        return median, mad
    
    def fit_file(
        self, 
        file_path: str, 
        feature_columns: Optional[List[str]] = None
    ) -> 'PerFileMADNormalizer':
        """
        Fit normalization statistics on a single SKAB file.
        
        Args:
            file_path: Path to the CSV file.
            feature_columns: List of column names to normalize. If None,
                           auto-detects numeric columns excluding 'timestamp'.
        
        Returns:
            self for method chaining.
        """
        # Load data
        df: pd.DataFrame = pd.read_csv(file_path)
        
        # Auto-detect feature columns if not specified
        if feature_columns is None:
            feature_columns = [
                col for col in df.columns 
                if col != 'timestamp' and df[col].dtype in ['float64', 'int64', 'float32', 'int32']
            ]
        
        # Extract numeric data
        data: np.ndarray = df[feature_columns].values.astype(np.float32)
        
        # Compute statistics
        median, mad = self._compute_mad_stats(data)
        
        # Cache statistics with file identifier
        file_key: str = Path(file_path).stem
        self.stats_cache[file_key] = {
            'median': median,
            'mad': mad,
            'feature_columns': feature_columns
        }
        
        return self
    
    def transform_file(
        self, 
        file_path: str,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Apply MAD normalization to a SKAB file using pre-computed statistics.
        
        Args:
            file_path: Path to the CSV file.
            feature_columns: List of column names to normalize. Must match
                           those used in fit_file.
        
        Returns:
            Normalized data as numpy array of shape (T, C).
        
        Raises:
            ValueError: If file statistics are not in cache.
        """
        file_key: str = Path(file_path).stem
        
        if file_key not in self.stats_cache:
            raise ValueError(
                f"File '{file_key}' not found in stats cache. "
                f"Call fit_file() first."
            )
        
        # Load data
        df: pd.DataFrame = pd.read_csv(file_path)
        
        # Get cached statistics
        cached_stats: Dict[str, np.ndarray] = self.stats_cache[file_key]
        if feature_columns is None:
            feature_columns = cached_stats['feature_columns']
        
        data: np.ndarray = df[feature_columns].values.astype(np.float32)
        median: np.ndarray = cached_stats['median']
        mad: np.ndarray = cached_stats['mad']
        
        # Apply normalization: (x - median) / (MAD + epsilon)
        normalized_data: np.ndarray = (data - median) / (mad + self.epsilon)
        
        return normalized_data
    
    def fit_transform_file(
        self, 
        file_path: str,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Fit and transform a single file in one operation.
        
        Args:
            file_path: Path to the CSV file.
            feature_columns: List of column names to normalize.
        
        Returns:
            Normalized data as numpy array of shape (T, C).
        """
        self.fit_file(file_path, feature_columns)
        return self.transform_file(file_path, feature_columns)
    
    def get_stats(self, file_key: str) -> Dict[str, np.ndarray]:
        """
        Retrieve cached statistics for a specific file.
        
        Args:
            file_key: Stem name of the file (without extension).
        
        Returns:
            Dictionary containing 'median', 'mad', and 'feature_columns'.
        """
        if file_key not in self.stats_cache:
            raise KeyError(f"File '{file_key}' not found in stats cache.")
        
        return self.stats_cache[file_key].copy()
    
    def clear_cache(self) -> None:
        """Clear all cached statistics."""
        self.stats_cache.clear()


def load_skab_file_with_metadata(
    file_path: str,
    normalizer: Optional[PerFileMADNormalizer] = None,
    feature_columns: Optional[List[str]] = None
) -> Tuple[np.ndarray, Dict[str, any]]:
    """
    Load a SKAB CSV file with optional MAD normalization and metadata.
    
    Args:
        file_path: Path to the CSV file.
        normalizer: Optional PerFileMADNormalizer instance. If provided,
                   applies normalization; otherwise returns raw data.
        feature_columns: List of column names to process.
    
    Returns:
        Tuple containing:
            - data: Normalized or raw data of shape (T, C).
            - metadata: Dictionary with file info, statistics, and column names.
    """
    df: pd.DataFrame = pd.read_csv(file_path)
    file_key: str = Path(file_path).stem
    
    # Auto-detect feature columns
    if feature_columns is None:
        feature_columns = [
            col for col in df.columns 
            if col != 'timestamp' and df[col].dtype in ['float64', 'int64', 'float32', 'int32']
        ]
    
    # Check for anomaly labels (common in SKAB dataset)
    has_anomaly_col: bool = 'anomaly' in df.columns
    anomaly_labels: Optional[np.ndarray] = None
    if has_anomaly_col:
        anomaly_labels = df['anomaly'].values.astype(np.float32)
    
    # Extract feature data
    data: np.ndarray = df[feature_columns].values.astype(np.float32)
    
    # Apply normalization if normalizer provided
    if normalizer is not None:
        if file_key not in normalizer.stats_cache:
            normalizer.fit_file(file_path, feature_columns)
        data = normalizer.transform_file(file_path, feature_columns)
    
    # Build metadata
    metadata: Dict[str, any] = {
        'file_key': file_key,
        'file_path': file_path,
        'feature_columns': feature_columns,
        'num_timesteps': data.shape[0],
        'num_features': data.shape[1],
        'has_anomaly_labels': has_anomaly_col,
        'anomaly_labels': anomaly_labels,
        'raw_stats': {
            'mean': np.mean(data, axis=0),
            'std': np.std(data, axis=0),
            'min': np.min(data, axis=0),
            'max': np.max(data, axis=0)
        }
    }
    
    if normalizer is not None and file_key in normalizer.stats_cache:
        stats: Dict[str, np.ndarray] = normalizer.stats_cache[file_key]
        metadata['normalization_stats'] = {
            'median': stats['median'],
            'mad': stats['mad']
        }
    
    return data, metadata


def process_skab_directory(
    directory_path: str,
    normalize: bool = True,
    file_extension: str = '.csv'
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict], PerFileMADNormalizer]:
    """
    Process all SKAB files in a directory with per-file MAD normalization.
    
    Args:
        directory_path: Path to directory containing SKAB CSV files.
        normalize: Whether to apply MAD normalization.
        file_extension: File extension to filter (default: '.csv').
    
    Returns:
        Tuple containing:
            - data_dict: Dictionary mapping file keys to normalized data arrays.
            - metadata_dict: Dictionary mapping file keys to metadata dicts.
            - normalizer: The fitted PerFileMADNormalizer instance.
    """
    dir_path: Path = Path(directory_path)
    
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory '{directory_path}' does not exist.")
    
    # Find all matching files
    file_paths: List[Path] = list(dir_path.glob(f'*{file_extension}'))
    
    if len(file_paths) == 0:
        raise ValueError(f"No files with extension '{file_extension}' found in '{directory_path}'.")
    
    # Initialize normalizer
    normalizer: PerFileMADNormalizer = PerFileMADNormalizer() if normalize else None
    
    data_dict: Dict[str, np.ndarray] = {}
    metadata_dict: Dict[str, Dict] = {}
    
    for file_path in file_paths:
        try:
            data, metadata = load_skab_file_with_metadata(
                str(file_path),
                normalizer=normalizer,
                feature_columns=None  # Auto-detect
            )
            
            file_key: str = metadata['file_key']
            data_dict[file_key] = data
            metadata_dict[file_key] = metadata
            
            print(f"Processed: {file_key} | Shape: {data.shape}")
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue
    
    return data_dict, metadata_dict, normalizer


if __name__ == '__main__':
    # Example usage demonstration
    print("Per-File MAD Normalization Module for SKAB Dataset")
    print("=" * 60)
    print("\nKey Features:")
    print("  - Computes median/MAD on first 50% of each file only")
    print("  - Prevents leakage from fault periods to baseline")
    print("  - Handles setpoint shifts between experiments")
    print("  - No global StandardScaler across files")
    print("\nUsage:")
    print("  normalizer = PerFileMADNormalizer()")
    print("  data = normalizer.fit_transform_file('path/to/file.csv')")
    print("\n" + "=" * 60)
