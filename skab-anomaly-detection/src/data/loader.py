"""SKAB dataset loader with proper handling of folder structure and column aliases."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class SKABLoader:
    """
    Loader for the SKAB (Skoltech Anomaly Benchmark) dataset.
    
    This loader handles the unique structure of SKAB where file names
    collide across folders (e.g., valve1/1.csv, valve2/1.csv). It prepends
    the parent folder name to create unique file IDs.
    
    Attributes:
        raw_dir: Path to the raw data directory.
        sensor_channels: List of sensor channel names to load.
        column_aliases: Dictionary mapping alternative column names to standard names.
    """
    
    def __init__(
        self,
        raw_dir: Path,
        sensor_channels: Optional[list[str]] = None,
        column_aliases: Optional[dict[str, str]] = None,
    ):
        """
        Initialize the SKAB loader.
        
        Args:
            raw_dir: Path to the raw SKAB data directory.
            sensor_channels: List of sensor channel names. If None, uses default SKAB channels.
            column_aliases: Dictionary for column name aliasing (e.g., {"RateRMS": "VolumeFlowRateRMS"}).
        
        Raises:
            ValueError: If raw_dir does not exist.
        """
        self.raw_dir = Path(raw_dir)
        if not self.raw_dir.exists():
            raise ValueError(f"Raw data directory does not exist: {raw_dir}")
        
        # Default SKAB sensor channels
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
        
        # Column aliases for compatibility with different SKAB versions
        self.column_aliases = column_aliases or {"RateRMS": "VolumeFlowRateRMS"}
        
        logger.info(f"Initialized SKABLoader with raw_dir={self.raw_dir}")
        logger.info(f"Sensor channels: {self.sensor_channels}")
        logger.info(f"Column aliases: {self.column_aliases}")
    
    def _get_csv_files(self) -> list[Path]:
        """
        Find all CSV files in the raw directory recursively.
        
        Returns:
            list[Path]: Sorted list of paths to CSV files.
        """
        csv_files = sorted(self.raw_dir.rglob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files in {self.raw_dir}")
        return csv_files
    
    def _create_file_id(self, file_path: Path) -> str:
        """
        Create a unique file ID by prepending the parent folder name.
        
        This is CRITICAL because SKAB has colliding file names across folders:
        - valve1/1.csv, valve2/1.csv, other/1.csv would all become "1.csv"
        - We prepend the parent folder: valve1_1.csv, valve2_1.csv, other_1.csv
        
        Args:
            file_path: Path to the CSV file.
        
        Returns:
            str: Unique file ID (e.g., "valve1_1.csv").
        """
        parent_name = file_path.parent.name
        file_name = file_path.name
        return f"{parent_name}_{file_name}"
    
    def _load_single_file(self, file_path: Path) -> pd.DataFrame:
        """
        Load a single CSV file with proper column handling.
        
        Args:
            file_path: Path to the CSV file.
        
        Returns:
            pd.DataFrame: Loaded DataFrame with standardized column names.
        
        Raises:
            RuntimeError: If file cannot be loaded or has unexpected structure.
        """
        try:
            # Try reading with semicolon separator first (common in SKAB)
            df = pd.read_csv(file_path, sep=";")
        except Exception:
            # Fall back to comma separator
            df = pd.read_csv(file_path, sep=",")
        
        if df.empty:
            raise RuntimeError(f"Empty file: {file_path}")
        
        # Apply column aliases
        df = df.rename(columns=self.column_aliases)
        
        # Check that required columns exist
        missing_cols = set(self.sensor_channels) - set(df.columns)
        if missing_cols:
            logger.warning(
                f"Missing columns in {file_path}: {missing_cols}. "
                "Available columns: {df.columns.tolist()}"
            )
        
        # Create unique file ID
        file_id = self._create_file_id(file_path)
        df["file_id"] = file_id
        
        # Handle anomaly-free files (no anomaly column)
        if "anomaly" not in df.columns:
            logger.debug(f"File {file_id} has no anomaly column, assigning 0")
            df["anomaly"] = 0
        
        if "changepoint" not in df.columns:
            df["changepoint"] = 0
        
        # Extract fault type from parent folder name
        fault_type = file_path.parent.name
        df["fault_type"] = fault_type
        
        return df
    
    def load_all(self) -> pd.DataFrame:
        """
        Load all CSV files and concatenate into a single DataFrame.
        
        Returns:
            pd.DataFrame: Combined DataFrame with all experiments.
        
        Raises:
            RuntimeError: If no CSV files are found.
        """
        csv_files = self._get_csv_files()
        
        if len(csv_files) == 0:
            raise RuntimeError(f"No CSV files found in {self.raw_dir}")
        
        dfs = []
        for file_path in csv_files:
            try:
                df = self._load_single_file(file_path)
                dfs.append(df)
                logger.debug(f"Loaded {file_path} with {len(df)} rows")
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                continue
        
        if len(dfs) == 0:
            raise RuntimeError("No files could be loaded successfully")
        
        combined_df = pd.concat(dfs, ignore_index=True)
        
        logger.info(
            f"Loaded {len(dfs)} files with total {len(combined_df)} rows"
        )
        logger.info(
            f"Unique file IDs: {combined_df['file_id'].nunique()}"
        )
        logger.info(
            f"Fault types: {combined_df['fault_type'].value_counts().to_dict()}"
        )
        
        return combined_df
    
    def get_file_ids(self) -> list[str]:
        """
        Get list of all unique file IDs.
        
        Returns:
            list[str]: Sorted list of unique file IDs.
        """
        csv_files = self._get_csv_files()
        return sorted([self._create_file_id(f) for f in csv_files])
    
    def get_fault_types(self) -> list[str]:
        """
        Get list of all fault types (parent folder names).
        
        Returns:
            list[str]: List of unique fault types.
        """
        csv_files = self._get_csv_files()
        fault_types = sorted(set(f.parent.name for f in csv_files))
        return fault_types


def load_skab_dataset(
    raw_dir: Path,
    sensor_channels: Optional[list[str]] = None,
    column_aliases: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Convenience function to load SKAB dataset.
    
    Args:
        raw_dir: Path to the raw SKAB data directory.
        sensor_channels: List of sensor channel names.
        column_aliases: Dictionary for column name aliasing.
    
    Returns:
        pd.DataFrame: Combined DataFrame with all experiments.
    """
    loader = SKABLoader(
        raw_dir=raw_dir,
        sensor_channels=sensor_channels,
        column_aliases=column_aliases,
    )
    return loader.load_all()
