"""Sliding window generator with file boundary isolation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class WindowMetadata:
    """Metadata for a single sliding window."""

    file_id: str
    start_idx: int
    end_idx: int
    label_point: int  # Label at last timestep
    anomaly_fraction: float  # Fraction of anomalous timesteps in window
    fault_type: str
    split: str  # train/val/test
    window_idx: int  # Index within file


class SlidingWindowGenerator:
    """
    Generate sliding windows from SKAB dataset with file boundary isolation.
    
    CRITICAL: Windows NEVER cross file boundaries. Each file is windowed
    independently to prevent data leakage between experiments.
    
    Attributes:
        window_size: Number of timesteps per window (T).
        stride: Stride between consecutive windows (S).
        sensor_channels: List of sensor channel names.
        label_column: Name of the anomaly label column.
    """
    
    def __init__(
        self,
        window_size: int = 64,
        stride: int = 1,
        sensor_channels: list[str] | None = None,
        label_column: str = "anomaly",
    ):
        """
        Initialize the sliding window generator.
        
        Args:
            window_size: Number of timesteps per window (default 64).
            stride: Stride between windows (default 1 for max resolution).
            sensor_channels: List of sensor channel names.
            label_column: Name of the anomaly label column.
        
        Raises:
            ValueError: If window_size < 2 or stride < 1.
        """
        if window_size < 2:
            raise ValueError(f"window_size must be >= 2, got {window_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        
        self.window_size = window_size
        self.stride = stride
        self.sensor_channels = sensor_channels or [
            "Accelerometer1RMS",
            "Accelerometer2RMS",
            "Current",
            "Pressure",
            "Temperature",
            "Thermocouple",
            "Voltage",
            "VolumeFlowRateRMS",
        ]
        self.label_column = label_column
        
        logger.info(
            f"Initialized SlidingWindowGenerator: T={window_size}, S={stride}"
        )
    
    def _window_single_file(
        self,
        file_df: pd.DataFrame,
    ) -> Iterator[tuple[np.ndarray, WindowMetadata]]:
        """
        Generate windows from a single file.
        
        Args:
            file_df: DataFrame for a single file.
        
        Yields:
            Iterator[tuple[np.ndarray, WindowMetadata]]: 
                Window data and metadata.
        """
        n_timesteps = len(file_df)
        
        # Number of windows: K = floor((N - T) / S) + 1
        n_windows = (n_timesteps - self.window_size) // self.stride + 1
        
        if n_windows <= 0:
            logger.warning(
                f"File {file_df['file_id'].iloc[0]} has only {n_timesteps} "
                f"timesteps, need at least {self.window_size}"
            )
            return
        
        labels = file_df[self.label_column].values
        fault_type = file_df["fault_type"].iloc[0]
        split = file_df["split"].iloc[0] if "split" in file_df.columns else "unknown"
        file_id = file_df["file_id"].iloc[0]
        
        for i in range(n_windows):
            start_idx = i * self.stride
            end_idx = start_idx + self.window_size
            
            # Extract window data
            window_data = file_df.iloc[start_idx:end_idx][
                self.sensor_channels
            ].values
            
            # Label at last timestep (point-based evaluation)
            label_point = int(labels[end_idx - 1])
            
            # Anomaly fraction within window
            window_labels = labels[start_idx:end_idx]
            anomaly_fraction = float(np.mean(window_labels))
            
            metadata = WindowMetadata(
                file_id=file_id,
                start_idx=start_idx,
                end_idx=end_idx,
                label_point=label_point,
                anomaly_fraction=anomaly_fraction,
                fault_type=fault_type,
                split=split,
                window_idx=i,
            )
            
            yield window_data, metadata
    
    def generate(
        self,
        df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, list[WindowMetadata]]:
        """
        Generate all windows from a DataFrame.
        
        Args:
            df: DataFrame with file_id, sensor channels, and labels.
        
        Returns:
            tuple[np.ndarray, np.ndarray, list[WindowMetadata]]:
                X: Window data array of shape (n_windows, T, F)
                y: Point labels array of shape (n_windows,)
                metadata: List of WindowMetadata objects
        """
        all_windows = []
        all_labels = []
        all_metadata = []
        
        for file_id in df["file_id"].unique():
            file_mask = df["file_id"] == file_id
            file_df = df.loc[file_mask].reset_index(drop=True)
            
            for window_data, metadata in self._window_single_file(file_df):
                all_windows.append(window_data)
                all_labels.append(metadata.label_point)
                all_metadata.append(metadata)
        
        X = np.array(all_windows)  # Shape: (n_windows, T, F)
        y = np.array(all_labels)  # Shape: (n_windows,)
        
        logger.info(
            f"Generated {len(all_windows)} windows from "
            f"{df['file_id'].nunique()} files"
        )
        
        # Log class distribution
        anomaly_count = int(y.sum())
        normal_count = len(y) - anomaly_count
        logger.info(
            f"Class distribution: normal={normal_count}, anomaly={anomaly_count}, "
            f"ratio={anomaly_count/len(y):.3f}"
        )
        
        return X, y, all_metadata
    
    def generate_with_metadata_df(
        self,
        df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Generate windows and return metadata as DataFrame.
        
        Args:
            df: Input DataFrame.
        
        Returns:
            tuple[np.ndarray, np.ndarray, pd.DataFrame]:
                X: Window data
                y: Labels
                metadata_df: Metadata DataFrame
        """
        X, y, metadata_list = self.generate(df)
        
        # Convert metadata to DataFrame
        metadata_dict = {
            "file_id": [m.file_id for m in metadata_list],
            "start_idx": [m.start_idx for m in metadata_list],
            "end_idx": [m.end_idx for m in metadata_list],
            "label_point": [m.label_point for m in metadata_list],
            "anomaly_fraction": [m.anomaly_fraction for m in metadata_list],
            "fault_type": [m.fault_type for m in metadata_list],
            "split": [m.split for m in metadata_list],
            "window_idx": [m.window_idx for m in metadata_list],
        }
        metadata_df = pd.DataFrame(metadata_dict)
        
        return X, y, metadata_df


def generate_windows(
    df: pd.DataFrame,
    window_size: int = 64,
    stride: int = 1,
    sensor_channels: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[WindowMetadata]]:
    """
    Convenience function to generate sliding windows.
    
    Args:
        df: Input DataFrame with file_id and sensor columns.
        window_size: Window size (T).
        stride: Stride (S).
        sensor_channels: List of sensor channel names.
    
    Returns:
        tuple[np.ndarray, np.ndarray, list[WindowMetadata]]:
            X, y, and metadata list.
    """
    generator = SlidingWindowGenerator(
        window_size=window_size,
        stride=stride,
        sensor_channels=sensor_channels,
    )
    return generator.generate(df)
