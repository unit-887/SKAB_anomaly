"""
Sliding Window Dataset with File Boundary Isolation for SKAB.

This module implements a PyTorch Dataset that creates sliding windows from
multi-channel time-series data while STRICTLY enforcing file boundaries.
Windows NEVER cross between different SKAB files to prevent data leakage.

Key Constraints:
    - No window spans across two separate CSV files
    - Each sample is contained within a single file's temporal sequence
    - Supports both training (with labels) and inference modes
    - Preserves temporal ordering within files
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from data.preprocessing import PerFileMADNormalizer, load_skab_file_with_metadata


class SlidingWindowDataset(Dataset):
    """
    PyTorch Dataset for SKAB time-series with strict file boundary isolation.
    
    Creates sliding windows from pre-processed time-series data without
    crossing file boundaries. Each window is a self-contained sample from
    a single file.
    
    Mathematical Formulation:
        For file f with T_timesteps and window size W with stride S:
        Windows = {f[t:t+W] : t ∈ {0, S, 2S, ..., T-W}}
        
        NO window crosses file boundaries: t+W ≤ T_f for all windows in file f.
    
    Attributes:
        data_dict (Dict[str, np.ndarray]): Normalized data per file.
        metadata_dict (Dict[str, Dict]): Metadata per file including labels.
        window_size (int): Length of each sliding window (T).
        stride (int): Step size between consecutive windows.
        samples (List[Tuple[str, int, int]]): List of (file_key, start_idx, end_idx).
    """
    
    def __init__(
        self,
        data_dict: Dict[str, np.ndarray],
        metadata_dict: Dict[str, Dict],
        window_size: int = 100,
        stride: int = 10,
        include_labels: bool = True,
        min_anomaly_ratio: Optional[float] = None
    ) -> None:
        """
        Initialize the sliding window dataset.
        
        Args:
            data_dict: Dictionary mapping file keys to normalized data arrays
                      of shape (T_f, C) where T_f is file-specific timesteps.
            metadata_dict: Dictionary mapping file keys to metadata dicts
                          containing 'anomaly_labels' if available.
            window_size: Length of each sliding window (time steps).
            stride: Step size between consecutive windows.
            include_labels: Whether to include anomaly labels in samples.
            min_anomaly_ratio: If set, filter windows with anomaly ratio below
                              this threshold (for creating balanced datasets).
        
        Raises:
            ValueError: If window_size exceeds any file's length.
        """
        super().__init__()
        
        self.data_dict: Dict[str, np.ndarray] = data_dict
        self.metadata_dict: Dict[str, Dict] = metadata_dict
        self.window_size: int = window_size
        self.stride: int = stride
        self.include_labels: bool = include_labels
        self.min_anomaly_ratio: Optional[float] = min_anomaly_ratio
        
        # Validate window size against all files
        self._validate_window_size()
        
        # Build sample index mapping (file_key, start_idx, end_idx)
        self.samples: List[Tuple[str, int, int]] = self._build_sample_index()
        
        # Cache number of features from first file
        if len(data_dict) > 0:
            first_key: str = list(data_dict.keys())[0]
            self.num_features: int = data_dict[first_key].shape[1]
        else:
            self.num_features: int = 0
    
    def _validate_window_size(self) -> None:
        """Validate that window_size doesn't exceed any file's length."""
        for file_key, data in self.data_dict.items():
            T: int = data.shape[0]
            if T < self.window_size:
                raise ValueError(
                    f"File '{file_key}' has {T} timesteps, which is less than "
                    f"window_size={self.window_size}. Cannot create windows."
                )
    
    def _build_sample_index(self) -> List[Tuple[str, int, int]]:
        """
        Build index of all valid windows respecting file boundaries.
        
        Returns:
            List of tuples (file_key, start_idx, end_idx) for each window.
        """
        samples: List[Tuple[str, int, int]] = []
        
        for file_key, data in self.data_dict.items():
            T: int = data.shape[0]
            
            # Generate all valid window start positions within this file
            # Window must fit entirely: start + window_size <= T
            max_start: int = T - self.window_size
            
            for start_idx in range(0, max_start + 1, self.stride):
                end_idx: int = start_idx + self.window_size
                
                # Check anomaly ratio filtering if specified
                if self.min_anomaly_ratio is not None and self.include_labels:
                    metadata: Dict = self.metadata_dict[file_key]
                    if metadata.get('has_anomaly_labels', False):
                        labels: np.ndarray = metadata['anomaly_labels'][start_idx:end_idx]
                        anomaly_ratio: float = np.mean(labels)
                        
                        # Skip windows with too few anomalies (for positive sampling)
                        # or too many anomalies (for negative sampling)
                        if anomaly_ratio < self.min_anomaly_ratio:
                            continue
                
                # CRITICAL: This window is strictly within file boundaries
                # start_idx >= 0 and end_idx <= T_f for this specific file
                samples.append((file_key, start_idx, end_idx))
        
        return samples
    
    def __len__(self) -> int:
        """Return total number of windows across all files."""
        return len(self.samples)
    
    def __getitem__(
        self, idx: int
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, str, int],  # With labels
        Tuple[torch.Tensor, str, int]                  # Without labels
    ]:
        """
        Retrieve a single sliding window sample.
        
        Args:
            idx: Index into the samples list.
        
        Returns:
            If include_labels=True:
                Tuple of (data_window, label_window, file_key, start_idx)
                - data_window: Tensor of shape (C, T) [channel-first for Conv nets]
                - label_window: Tensor of shape (T,) binary anomaly labels
                - file_key: String identifier of source file
                - start_idx: Starting position in original file
            If include_labels=False:
                Tuple of (data_window, file_key, start_idx)
        """
        file_key, start_idx, end_idx = self.samples[idx]
        
        # Extract window from the specific file (NO cross-file access)
        data: np.ndarray = self.data_dict[file_key][start_idx:end_idx, :]
        
        # Transpose to (C, T) format for PyTorch Conv1d/Transformer inputs
        data_tensor: torch.Tensor = torch.from_numpy(data).float().permute(1, 0)
        
        if self.include_labels and self.metadata_dict[file_key].get('has_anomaly_labels', False):
            labels: np.ndarray = self.metadata_dict[file_key]['anomaly_labels'][start_idx:end_idx]
            label_tensor: torch.Tensor = torch.from_numpy(labels).float()
            return data_tensor, label_tensor, file_key, start_idx
        else:
            return data_tensor, file_key, start_idx
    
    def get_file_statistics(self) -> Dict[str, Dict[str, Any]]:
        """
        Compute statistics about windows per file.
        
        Returns:
            Dictionary with per-file stats: num_windows, total_timesteps,
            anomaly_ratio (if labels available).
        """
        stats: Dict[str, Dict[str, Any]] = {}
        
        for file_key in self.data_dict.keys():
            file_samples: List[Tuple] = [
                s for s in self.samples if s[0] == file_key
            ]
            
            file_stats: Dict[str, Any] = {
                'num_windows': len(file_samples),
                'total_timesteps': self.data_dict[file_key].shape[0],
                'num_features': self.data_dict[file_key].shape[1]
            }
            
            # Compute anomaly statistics if labels exist
            if (self.include_labels and 
                self.metadata_dict[file_key].get('has_anomaly_labels', False)):
                all_labels: np.ndarray = self.metadata_dict[file_key]['anomaly_labels']
                file_stats['global_anomaly_ratio'] = float(np.mean(all_labels))
                
                # Per-window anomaly ratios
                window_ratios: List[float] = []
                for _, start, end in file_samples:
                    window_labels: np.ndarray = all_labels[start:end]
                    window_ratios.append(float(np.mean(window_labels)))
                
                file_stats['avg_window_anomaly_ratio'] = np.mean(window_ratios)
                file_stats['std_window_anomaly_ratio'] = np.std(window_ratios)
            
            stats[file_key] = file_stats
        
        return stats
    
    def split_by_file(
        self, file_keys: List[str]
    ) -> 'SlidingWindowDataset':
        """
        Create a subset dataset containing only specified files.
        
        Args:
            file_keys: List of file keys to include in the subset.
        
        Returns:
            New SlidingWindowDataset with only the specified files.
        """
        subset_data: Dict[str, np.ndarray] = {
            k: v for k, v in self.data_dict.items() if k in file_keys
        }
        subset_metadata: Dict[str, Dict] = {
            k: v for k, v in self.metadata_dict.items() if k in file_keys
        }
        
        return SlidingWindowDataset(
            data_dict=subset_data,
            metadata_dict=subset_metadata,
            window_size=self.window_size,
            stride=self.stride,
            include_labels=self.include_labels,
            min_anomaly_ratio=self.min_anomaly_ratio
        )


def create_file_level_splits(
    data_dict: Dict[str, np.ndarray],
    metadata_dict: Dict[str, Dict],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
    stratify_by_anomaly: bool = False
) -> Tuple[List[str], List[str], List[str]]:
    """
    Create file-level train/val/test splits WITHOUT shuffling time-series.
    
    Splits are performed at the FILE level, not sample level, to ensure
    complete temporal isolation between partitions. This prevents any
    temporal leakage where training windows might be adjacent to test windows
    from the same continuous recording.
    
    Args:
        data_dict: Dictionary of file data.
        metadata_dict: Dictionary of file metadata.
        train_ratio: Proportion of files for training.
        val_ratio: Proportion of files for validation.
        test_ratio: Proportion of files for testing.
        seed: Random seed for reproducibility.
        stratify_by_anomaly: If True, attempt to balance anomaly presence
                            across splits (experimental).
    
    Returns:
        Tuple of (train_files, val_files, test_files) as lists of file keys.
    
    Raises:
        ValueError: If ratios don't sum to 1.0.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Ratios must sum to 1.0: {train_ratio} + {val_ratio} + {test_ratio} "
            f"= {train_ratio + val_ratio + test_ratio}"
        )
    
    file_keys: List[str] = list(data_dict.keys())
    n_files: int = len(file_keys)
    
    if n_files < 3:
        raise ValueError(
            f"Need at least 3 files for train/val/test splits, got {n_files}"
        )
    
    # Set random seed
    rng: np.random.Generator = np.random.default_rng(seed)
    
    # Shuffle file keys (NOT time-series data within files)
    shuffled_keys: List[str] = file_keys.copy()
    rng.shuffle(shuffled_keys)
    
    # Compute split indices
    train_end: int = int(n_files * train_ratio)
    val_end: int = train_end + int(n_files * val_ratio)
    
    train_files: List[str] = shuffled_keys[:train_end]
    val_files: List[str] = shuffled_keys[train_end:val_end]
    test_files: List[str] = shuffled_keys[val_end:]
    
    # Ensure no empty splits
    if len(train_files) == 0:
        train_files = [shuffled_keys[0]]
        if len(val_files) > 0:
            val_files = val_files[1:]
        elif len(test_files) > 0:
            test_files = test_files[1:]
    
    if len(val_files) == 0 and len(test_files) > 0:
        val_files = [test_files.pop(0)]
    
    if len(test_files) == 0:
        test_files = [val_files.pop(-1)]
    
    print(f"File-level splits created:")
    print(f"  Train: {len(train_files)} files - {train_files}")
    print(f"  Val:   {len(val_files)} files - {val_files}")
    print(f"  Test:  {len(test_files)} files - {test_files}")
    
    return train_files, val_files, test_files


def create_dataloaders(
    data_dict: Dict[str, np.ndarray],
    metadata_dict: Dict[str, Dict],
    train_files: List[str],
    val_files: List[str],
    test_files: List[str],
    window_size: int = 100,
    stride: int = 10,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train/val/test splits.
    
    Args:
        data_dict: Full dictionary of file data.
        metadata_dict: Full dictionary of file metadata.
        train_files: List of file keys for training.
        val_files: List of file keys for validation.
        test_files: List of file keys for testing.
        window_size: Sliding window size.
        stride: Sliding window stride.
        batch_size: Batch size for DataLoader.
        num_workers: Number of worker processes for data loading.
        pin_memory: Whether to pin memory for faster GPU transfer.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    # Create datasets for each split
    train_dataset: SlidingWindowDataset = SlidingWindowDataset(
        data_dict={k: data_dict[k] for k in train_files},
        metadata_dict={k: metadata_dict[k] for k in train_files},
        window_size=window_size,
        stride=stride,
        include_labels=True
    )
    
    val_dataset: SlidingWindowDataset = SlidingWindowDataset(
        data_dict={k: data_dict[k] for k in val_files},
        metadata_dict={k: metadata_dict[k] for k in val_files},
        window_size=window_size,
        stride=stride,
        include_labels=True
    )
    
    test_dataset: SlidingWindowDataset = SlidingWindowDataset(
        data_dict={k: data_dict[k] for k in test_files},
        metadata_dict={k: metadata_dict[k] for k in test_files},
        window_size=window_size,
        stride=stride,
        include_labels=True
    )
    
    # Create DataLoaders
    train_loader: DataLoader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle batches (not temporal order within files)
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Drop incomplete batches for stable BN stats
    )
    
    val_loader: DataLoader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # No shuffle for validation
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    test_loader: DataLoader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # No shuffle for testing
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    print(f"\nDataLoader statistics:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Example usage demonstration
    print("Sliding Window Dataset with File Boundary Isolation")
    print("=" * 60)
    print("\nKey Features:")
    print("  - Windows NEVER cross file boundaries")
    print("  - File-level train/val/test splits (no temporal leakage)")
    print("  - Preserves temporal ordering within each file")
    print("  - Supports anomaly ratio filtering for balanced sampling")
    print("\nUsage:")
    print("  dataset = SlidingWindowDataset(data_dict, metadata_dict, window_size=100)")
    print("  loader = DataLoader(dataset, batch_size=32)")
    print("\n" + "=" * 60)
