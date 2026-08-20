"""Schema validation for SKAB dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


# Expected schema for SKAB dataset
SKAB_SCHEMA = {
    "required_columns": [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Pressure",
        "Temperature",
        "Thermocouple",
        "Voltage",
    ],
    # VolumeFlowRateRMS or RateRMS (handled by alias)
    "optional_columns": ["VolumeFlowRateRMS", "RateRMS"],
    "label_columns": ["anomaly", "changepoint"],
    "metadata_columns": ["file_id", "fault_type"],
    "numeric_columns": [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Pressure",
        "Temperature",
        "Thermocouple",
        "Voltage",
        "VolumeFlowRateRMS",
        "RateRMS",
        "anomaly",
        "changepoint",
    ],
}


def validate_schema(
    df: pd.DataFrame,
    strict: bool = False,
) -> dict[str, Any]:
    """
    Validate DataFrame against expected SKAB schema.
    
    Args:
        df: DataFrame to validate.
        strict: If True, raise errors. If False, return warnings.
    
    Returns:
        dict[str, Any]: Validation report with keys:
            - valid: bool indicating overall validity
            - errors: list of error messages
            - warnings: list of warning messages
            - info: list of informational messages
    
    Raises:
        ValueError: If strict=True and validation fails.
    """
    report = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "info": [],
    }
    
    columns = set(df.columns)
    
    # Check required sensor columns
    missing_required = set(SKAB_SCHEMA["required_columns"]) - columns
    if missing_required:
        msg = f"Missing required columns: {missing_required}"
        report["errors"].append(msg)
        report["valid"] = False
    
    # Check at least one volume flow rate column
    has_flow_rate = any(
        col in columns for col in SKAB_SCHEMA["optional_columns"]
    )
    if not has_flow_rate:
        msg = (
            "Missing volume flow rate column. "
            f"Expected one of: {SKAB_SCHEMA['optional_columns']}"
        )
        report["warnings"].append(msg)
    
    # Check label columns (anomaly is optional for anomaly-free files)
    if "anomaly" not in columns:
        report["info"].append(
            "No 'anomaly' column found. This may be an anomaly-free file."
        )
    
    if "changepoint" not in columns:
        report["info"].append("No 'changepoint' column found.")
    
    # Check metadata columns
    if "file_id" not in columns:
        msg = "Missing 'file_id' column. Loader should add this."
        report["errors"].append(msg)
        report["valid"] = False
    
    if "fault_type" not in columns:
        msg = "Missing 'fault_type' column. Loader should add this."
        report["errors"].append(msg)
        report["valid"] = False
    
    # Check numeric columns that exist
    for col in SKAB_SCHEMA["numeric_columns"]:
        if col in columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                msg = f"Column '{col}' should be numeric but is {df[col].dtype}"
                report["errors"].append(msg)
                report["valid"] = False
    
    # Check for NaN values in sensor columns
    sensor_cols = [
        col
        for col in SKAB_SCHEMA["required_columns"] + SKAB_SCHEMA["optional_columns"]
        if col in columns
    ]
    nan_counts = {col: df[col].isna().sum() for col in sensor_cols}
    cols_with_nan = {k: v for k, v in nan_counts.items() if v > 0}
    if cols_with_nan:
        msg = f"Columns with NaN values: {cols_with_nan}"
        report["warnings"].append(msg)
    
    # Check anomaly label values
    if "anomaly" in columns:
        unique_anomalies = df["anomaly"].unique()
        if not all(a in [0, 1] for a in unique_anomalies):
            msg = f"Anomaly column should contain only 0 and 1, found: {unique_anomalies}"
            report["errors"].append(msg)
            report["valid"] = False
    
    # Check changepoint label values
    if "changepoint" in columns:
        unique_changepoints = df["changepoint"].unique()
        if not all(c in [0, 1] for c in unique_changepoints):
            msg = (
                f"Changepoint column should contain only 0 and 1, "
                f"found: {unique_changepoints}"
            )
            report["warnings"].append(msg)
    
    # Log report
    if report["errors"]:
        logger.error(f"Validation errors: {report['errors']}")
    if report["warnings"]:
        logger.warning(f"Validation warnings: {report['warnings']}")
    if report["info"]:
        logger.info(f"Validation info: {report['info']}")
    
    if not report["valid"] and strict:
        raise ValueError(f"Schema validation failed: {report['errors']}")
    
    return report


def validate_file(file_path: Path) -> dict[str, Any]:
    """
    Validate a single SKAB CSV file.
    
    Args:
        file_path: Path to the CSV file.
    
    Returns:
        dict[str, Any]: Validation report (see validate_schema).
    
    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file cannot be parsed as CSV.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Try reading with different separators
    df = None
    for sep in [";", ","]:
        try:
            df = pd.read_csv(file_path, sep=sep)
            break
        except Exception:
            continue
    
    if df is None or df.empty:
        raise ValueError(f"Could not parse CSV file: {file_path}")
    
    logger.debug(f"Validating file: {file_path} with {len(df)} rows")
    
    # Add temporary file_id for validation
    parent_name = file_path.parent.name
    df["file_id"] = f"{parent_name}_{file_path.name}"
    df["fault_type"] = parent_name
    
    return validate_schema(df, strict=False)


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Perform comprehensive validation on loaded SKAB dataset.
    
    Args:
        df: Combined DataFrame from SKABLoader.
    
    Returns:
        dict[str, Any]: Comprehensive validation report.
    """
    report = validate_schema(df, strict=False)
    
    # Additional dataset-level checks
    report["dataset_info"] = {
        "total_rows": len(df),
        "total_files": df["file_id"].nunique(),
        "fault_types": df["fault_type"].unique().tolist(),
        "fault_type_counts": df["fault_type"].value_counts().to_dict(),
        "anomaly_ratio": df["anomaly"].mean() if "anomaly" in df.columns else 0.0,
    }
    
    # Check for duplicate file_ids
    duplicate_files = df[df.duplicated(subset=["file_id"], keep=False)]
    if len(duplicate_files) > 0:
        report["warnings"].append(
            f"Found {len(duplicate_files)} rows with duplicate file_ids"
        )
    
    # Check time continuity within files
    if "datetime" in df.columns:
        report["info"].append("Dataset includes datetime column")
    
    logger.info(f"Dataset validation complete: {report['dataset_info']}")
    
    return report
