"""
Explanation Module for HMA-JEPA-MoS Anomaly Detection.

This module provides interpretability tools including:
- Integrated Gradients for sensor attribution
- Expert contribution analysis
- Router decision explanations
"""

from .attribution import (
    IntegratedGradientsAttribution,
    compute_sensor_attribution,
    explain_prediction,
)
from .report import (
    ExplanationReport,
    AttributionSummary,
    ExpertContribution,
    RouterDecision,
    generate_explanation_report,
)

__all__ = [
    "IntegratedGradientsAttribution",
    "compute_sensor_attribution",
    "explain_prediction",
    "ExplanationReport",
    "AttributionSummary",
    "ExpertContribution",
    "RouterDecision",
    "generate_explanation_report",
]
