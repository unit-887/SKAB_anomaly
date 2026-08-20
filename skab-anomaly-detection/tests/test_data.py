"""Tests for data pipeline components."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.loader import SKABLoader
from data.normalizer import PerFileNormalizer as PerFileMADNormalizer
from data.splitter import FileSplitter as FileLevelSplitter
from data.validator import validate_schema


class TestSKABLoader:
    """Tests for SKAB data loader."""

    def test_alias_mapping(self):
        """Test column alias mapping handles RateRMS vs VolumeFlowRateRMS."""
        # Create mock data with alternate column name
        data = {
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'Accelerometer1RMS': np.random.randn(100),
            'Accelerometer2RMS': np.random.randn(100),
            'Current': np.random.randn(100),
            'Pressure': np.random.randn(100),
            'Temperature': np.random.randn(100),
            'Thermocouple': np.random.randn(100),
            'Voltage': np.random.randn(100),
            'RateRMS': np.random.randn(100),  # Alternate name
            'anomaly': np.zeros(100, dtype=int),
            'changepoint': np.zeros(100, dtype=int),
        }
        df = pd.DataFrame(data)

        # Test validation - should pass without error
        result = validate_schema(df)
        assert result['valid'] is True

    def test_file_id_prepending(self):
        """Test that file IDs include folder names to avoid collisions."""
        # This is tested by checking the loader creates unique IDs
        loader = SKABLoader(data_dir=Path("/tmp/nonexistent"))
        
        # Test ID generation
        test_cases = [
            ("valve1", "1.csv", "valve1_1"),
            ("valve2", "1.csv", "valve2_1"),
            ("anomaly-free", "test.csv", "anomaly-free_test"),
            ("other", "10.csv", "other_10"),
        ]

        for folder, filename, expected in test_cases:
            file_id = loader._generate_file_id(folder, filename)
            assert file_id == expected, f"Expected {expected}, got {file_id}"


class TestPerFileMADNormalizer:
    """Tests for per-file MAD normalizer."""

    def test_normalization_preserves_shape(self):
        """Test that normalization preserves DataFrame shape."""
        np.random.seed(42)
        df = pd.DataFrame({
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'Accelerometer1RMS': np.random.randn(100) * 10 + 5,
            'Current': np.random.randn(100) * 2 + 10,
            'anomaly': np.zeros(100, dtype=int),
            'changepoint': np.zeros(100, dtype=int),
        })

        normalizer = PerFileMADNormalizer(normal_fraction=0.5)
        normalized = normalizer.normalize(df)

        assert normalized.shape == df.shape
        assert list(normalized.columns) == list(df.columns)

    def test_normal_fraction_used(self):
        """Test that only first normal_fraction is used for stats."""
        np.random.seed(42)
        
        # Create data where first half is normal, second half has anomaly
        normal_data = np.random.randn(50) * 1 + 0
        anomaly_data = np.random.randn(50) * 1 + 10  # Shifted
        
        df = pd.DataFrame({
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'sensor': np.concatenate([normal_data, anomaly_data]),
            'anomaly': np.array([0] * 50 + [1] * 50),
            'changepoint': np.array([0] * 49 + [1] + [0] * 50),
        })

        normalizer = PerFileMADNormalizer(normal_fraction=0.5)
        normalized = normalizer.normalize(df)

        # First half should be centered around 0 (normalized)
        first_half_mean = normalized['sensor'][:50].mean()
        assert abs(first_half_mean) < 1.0, "First half should be normalized to ~0"


class TestFileLevelSplitter:
    """Tests for file-level data splitter."""

    def test_split_ratios(self):
        """Test that split ratios are approximately correct."""
        files = [f"file_{i}" for i in range(100)]
        
        splitter = FileLevelSplitter(train_ratio=0.6, val_ratio=0.2, seed=42)
        train_files, val_files, test_files = splitter.split(files)

        assert len(train_files) == 60
        assert len(val_files) == 20
        assert len(test_files) == 20

    def test_ensure_in_train(self):
        """Test that specified files are always in training set."""
        files = [f"file_{i}" for i in range(10)]
        ensure_files = ["file_0", "file_5"]
        
        splitter = FileLevelSplitter(train_ratio=0.6, val_ratio=0.2, seed=42)
        train_files, val_files, test_files = splitter.split(files, ensure_in_train=ensure_files)

        for f in ensure_files:
            assert f in train_files, f"{f} should be in training set"

    def test_no_overlap(self):
        """Test that splits have no overlapping files."""
        files = [f"file_{i}" for i in range(100)]
        
        splitter = FileLevelSplitter(train_ratio=0.6, val_ratio=0.2, seed=42)
        train_files, val_files, test_files = splitter.split(files)

        all_files = train_files + val_files + test_files
        assert len(all_files) == len(set(all_files)), "Splits should not overlap"


class TestSKABValidator:
    """Tests for data validator."""

    def test_valid_dataframe(self):
        """Test validation of valid SKAB dataframe."""
        df = pd.DataFrame({
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'Accelerometer1RMS': np.random.randn(100),
            'Accelerometer2RMS': np.random.randn(100),
            'Current': np.random.randn(100),
            'Pressure': np.random.randn(100),
            'Temperature': np.random.randn(100),
            'Thermocouple': np.random.randn(100),
            'Voltage': np.random.randn(100),
            'VolumeFlowRateRMS': np.random.randn(100),
            'anomaly': np.zeros(100, dtype=int),
            'changepoint': np.zeros(100, dtype=int),
        })

        result = validate_schema(df)
        assert result["valid"] is True

    def test_missing_sensor_column(self):
        """Test validation fails with missing sensor column."""
        df = pd.DataFrame({
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'Accelerometer1RMS': np.random.randn(100),
            # Missing other columns
        })

        result = validate_schema(df)
        assert result["valid"] is False

    def test_alternate_rate_column(self):
        """Test validation accepts RateRMS as alternate name."""
        df = pd.DataFrame({
            'datetime': pd.date_range('2020-01-01', periods=100, freq='s'),
            'Accelerometer1RMS': np.random.randn(100),
            'Accelerometer2RMS': np.random.randn(100),
            'Current': np.random.randn(100),
            'Pressure': np.random.randn(100),
            'Temperature': np.random.randn(100),
            'Thermocouple': np.random.randn(100),
            'Voltage': np.random.randn(100),
            'RateRMS': np.random.randn(100),  # Alternate name
        })

        result = validate_schema(df)
        assert result["valid"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
