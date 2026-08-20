"""
Monitoring Module for Production Deployment.

This module provides drift detection and monitoring capabilities:
- Data drift detection (Wasserstein, KS test, PSI)
- Latent representation drift
- Router decision pattern drift
- Alarm quality tracking (FAR, MAR)
"""

from .drift import (
    DriftDetector,
    DriftMetrics,
    MonitoringReport,
    ProductionMonitor,
)

__all__ = [
    "DriftDetector",
    "DriftMetrics",
    "MonitoringReport",
    "ProductionMonitor",
]
