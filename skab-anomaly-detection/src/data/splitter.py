"""File-level data splitter for train/val/test splits."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

try:
    from skab_anomaly_detection.utils.seeding import get_rng
except ImportError:
    from utils.seeding import get_rng

logger = logging.getLogger(__name__)


class FileSplitter:
    """
    Split SKAB dataset at the FILE level (not row level).
    
    This is CRITICAL to prevent data leakage. Each CSV file represents
    a single experiment and must be kept intact in one split only.
    
    Attributes:
        train_ratio: Fraction of files for training.
        val_ratio: Fraction of files for validation.
        test_ratio: Fraction of files for testing.
        seed: Random seed for reproducibility.
    """
    
    def __init__(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: int = 42,
    ):
        """
        Initialize the file splitter.
        
        Args:
            train_ratio: Fraction of files for training (default 0.6).
            val_ratio: Fraction of files for validation (default 0.2).
            test_ratio: Fraction of files for testing (default 0.2).
            seed: Random seed for reproducibility.
        
        Raises:
            ValueError: If ratios don't sum to 1.0.
        """
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total}"
            )
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        
        logger.info(
            f"Initialized FileSplitter with ratios: "
            f"train={train_ratio}, val={val_ratio}, test={test_ratio}"
        )
    
    def _ensure_anomaly_free_in_train(
        self,
        file_ids: list[str],
        df: pd.DataFrame,
    ) -> list[str]:
        """
        Ensure anomaly-free files are always in training split.
        
        Args:
            file_ids: List of all file IDs.
            df: DataFrame with fault_type information.
        
        Returns:
            list[str]: Reordered file IDs with anomaly-free files first.
        """
        # Identify anomaly-free files (fault_type == "anomaly-free")
        anomaly_free_files = df[df["fault_type"] == "anomaly-free"][
            "file_id"
        ].unique().tolist()
        
        if len(anomaly_free_files) == 0:
            logger.warning("No anomaly-free files found in dataset")
            return file_ids
        
        # Put anomaly-free files at the beginning
        other_files = [f for f in file_ids if f not in anomaly_free_files]
        reordered = anomaly_free_files + other_files
        
        logger.info(
            f"Ensuring {len(anomaly_free_files)} anomaly-free files in training"
        )
        
        return reordered
    
    def split(
        self,
        df: pd.DataFrame,
        force_anomaly_free_train: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            df: Full DataFrame with file_id column.
            force_anomaly_free_train: If True, ensure anomaly-free files are in train.
        
        Returns:
            tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 
                Train, validation, and test DataFrames.
        """
        # Get unique file IDs
        file_ids = df["file_id"].unique().tolist()
        n_files = len(file_ids)
        
        logger.info(f"Splitting {n_files} unique files")
        
        # Ensure anomaly-free files are first (for training)
        if force_anomaly_free_train:
            file_ids = self._ensure_anomaly_free_in_train(file_ids, df)
        
        # Shuffle with seed (but keep anomaly-free files at front)
        rng = get_rng(self.seed)
        
        if force_anomaly_free_train:
            # Find where anomaly-free files end
            anomaly_free = df[df["fault_type"] == "anomaly-free"][
                "file_id"
            ].unique().tolist()
            n_anomaly_free = len(anomaly_free)
            
            # Shuffle only the non-anomaly-free files
            other_files = file_ids[n_anomaly_free:]
            rng.shuffle(other_files)
            shuffled_ids = file_ids[:n_anomaly_free] + other_files
        else:
            rng.shuffle(file_ids)
            shuffled_ids = file_ids
        
        # Calculate split indices
        n_train = int(np.round(n_files * self.train_ratio))
        n_val = int(np.round(n_files * self.val_ratio))
        
        train_ids = shuffled_ids[:n_train]
        val_ids = shuffled_ids[n_train : n_train + n_val]
        test_ids = shuffled_ids[n_train + n_val :]
        
        logger.info(f"Split sizes: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
        
        # Create split DataFrames
        train_df = df[df["file_id"].isin(train_ids)].copy()
        val_df = df[df["file_id"].isin(val_ids)].copy()
        test_df = df[df["file_id"].isin(test_ids)].copy()
        
        # Add split label
        train_df["split"] = "train"
        val_df["split"] = "val"
        test_df["split"] = "test"
        
        # Log statistics
        for name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            n_rows = len(split_df)
            n_files = split_df["file_id"].nunique()
            anomaly_ratio = split_df["anomaly"].mean() if "anomaly" in split_df.columns else 0.0
            logger.info(
                f"{name}: {n_rows} rows, {n_files} files, "
                f"anomaly ratio={anomaly_ratio:.3f}"
            )
        
        return train_df, val_df, test_df
    
    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        manifests_dir: Path,
    ) -> None:
        """
        Save split manifests to YAML files.
        
        Args:
            train_df: Training DataFrame.
            val_df: Validation DataFrame.
            test_df: Test DataFrame.
            manifests_dir: Directory to save manifest files.
        """
        manifests_dir.mkdir(parents=True, exist_ok=True)
        
        splits = {
            "train": train_df,
            "val": val_df,
            "test": test_df,
        }
        
        for split_name, split_df in splits.items():
            file_ids = sorted(split_df["file_id"].unique().tolist())
            manifest_path = manifests_dir / f"{split_name}_files.yaml"
            
            manifest_data = {
                "split": split_name,
                "n_files": len(file_ids),
                "n_rows": len(split_df),
                "file_ids": file_ids,
                "fault_types": split_df["fault_type"].value_counts().to_dict(),
            }
            
            with open(manifest_path, "w") as f:
                yaml.dump(manifest_data, f, default_flow_style=False)
            
            logger.info(f"Saved {split_name} manifest to {manifest_path}")


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
    manifests_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to create train/val/test splits.
    
    Args:
        df: Full DataFrame with file_id column.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed.
        manifests_dir: Optional directory to save manifests.
    
    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 
            Train, validation, and test DataFrames.
    """
    splitter = FileSplitter(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    
    train_df, val_df, test_df = splitter.split(df)
    
    if manifests_dir is not None:
        splitter.save_splits(train_df, val_df, test_df, manifests_dir)
    
    return train_df, val_df, test_df
