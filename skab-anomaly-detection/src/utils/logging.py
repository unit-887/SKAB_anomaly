"""Logging utilities for structured logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    Set up a structured logger with console and optional file output.
    
    Args:
        name: Logger name (typically __name__).
        level: Logging level (e.g., logging.INFO, logging.DEBUG).
        log_file: Optional path to log file. If None, only console output.
    
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class MetricLogger:
    """Logger for tracking training metrics."""
    
    def __init__(self, window_size: int = 100):
        """
        Initialize metric logger.
        
        Args:
            window_size: Window size for running average.
        """
        self.window_size = window_size
        self.metrics: dict[str, list[float]] = {}
        self.running_sums: dict[str, float] = {}
        self.running_counts: dict[str, int] = {}
    
    def update(self, name: str, value: float) -> None:
        """
        Update a metric with a new value.
        
        Args:
            name: Metric name.
            value: Metric value.
        """
        if name not in self.metrics:
            self.metrics[name] = []
            self.running_sums[name] = 0.0
            self.running_counts[name] = 0
        
        self.metrics[name].append(value)
        
        # Keep only last window_size values
        if len(self.metrics[name]) > self.window_size:
            old_value = self.metrics[name].pop(0)
            self.running_sums[name] -= old_value
            self.running_counts[name] -= 1
        
        self.running_sums[name] += value
        self.running_counts[name] += 1
    
    def get_average(self, name: str) -> float:
        """
        Get running average of a metric.
        
        Args:
            name: Metric name.
        
        Returns:
            float: Running average, or 0.0 if metric doesn't exist.
        """
        if name not in self.running_sums or self.running_counts[name] == 0:
            return 0.0
        return self.running_sums[name] / self.running_counts[name]
    
    def get_all_averages(self) -> dict[str, float]:
        """
        Get running averages of all tracked metrics.
        
        Returns:
            dict[str, float]: Dictionary of metric names to averages.
        """
        return {
            name: self.get_average(name)
            for name in self.metrics.keys()
        }
    
    def reset(self) -> None:
        """Reset all tracked metrics."""
        self.metrics.clear()
        self.running_sums.clear()
        self.running_counts.clear()
