"""
Explanation report generation for anomaly detection predictions.

This module generates structured reports explaining model predictions,
including sensor attributions, expert contributions, and routing decisions.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import json
from pathlib import Path


@dataclass
class AttributionSummary:
    """Summary of attribution scores for a prediction."""
    
    sensor_names: List[str]
    attribution_scores: Dict[str, float]
    top_sensors: List[tuple]  # (sensor_name, score)
    timestep_range: tuple  # (start, end)
    prediction_type: str  # "anomaly" or "normal"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "sensor_names": self.sensor_names,
            "attribution_scores": self.attribution_scores,
            "top_sensors": self.top_sensors,
            "timestep_range": self.timestep_range,
            "prediction_type": self.prediction_type,
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class ExpertContribution:
    """Contribution of each expert to the final prediction."""
    
    expert_id: int
    expert_name: str
    activation_probability: float
    nll_score: float
    contribution_weight: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "expert_id": self.expert_id,
            "expert_name": self.expert_name,
            "activation_probability": self.activation_probability,
            "nll_score": self.nll_score,
            "contribution_weight": self.contribution_weight,
        }


@dataclass
class RouterDecision:
    """Router routing decision information."""
    
    macro_class_probs: np.ndarray
    expert_probs: np.ndarray
    selected_experts: List[int]
    uncertainty_score: float
    is_hierarchical: bool
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "macro_class_probs": self.macro_class_probs.tolist(),
            "expert_probs": self.expert_probs.tolist(),
            "selected_experts": self.selected_experts,
            "uncertainty_score": float(self.uncertainty_score),
            "is_hierarchical": self.is_hierarchical,
        }


@dataclass
class ExplanationReport:
    """Complete explanation report for a prediction."""
    
    timestamp: str
    file_id: str
    window_indices: tuple  # (start, end)
    
    # Prediction
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    
    # Attribution
    attribution_summary: Optional[AttributionSummary] = None
    
    # Expert contributions
    expert_contributions: List[ExpertContribution] = field(default_factory=list)
    
    # Router decision
    router_decision: Optional[RouterDecision] = None
    
    # Score components
    score_components: Optional[Dict[str, float]] = None
    
    # Raw attribution data
    raw_attributions: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        report = {
            "timestamp": self.timestamp,
            "file_id": self.file_id,
            "window_indices": list(self.window_indices),
            "anomaly_score": float(self.anomaly_score),
            "threshold": float(self.threshold),
            "is_anomaly": bool(self.is_anomaly),
        }
        
        if self.attribution_summary is not None:
            report["attribution_summary"] = self.attribution_summary.to_dict()
        
        if self.expert_contributions:
            report["expert_contributions"] = [
                ec.to_dict() for ec in self.expert_contributions
            ]
        
        if self.router_decision is not None:
            report["router_decision"] = self.router_decision.to_dict()
        
        if self.score_components is not None:
            report["score_components"] = self.score_components
        
        return report
    
    def to_json(self, indent: int = 2) -> str:
        """Convert report to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
    
    def save(self, filepath: Path) -> None:
        """Save report to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            f.write(self.to_json(indent=2))
    
    def format_text(self) -> str:
        """Format report as human-readable text."""
        lines = [
            "=" * 60,
            "ANOMALY DETECTION EXPLANATION REPORT",
            "=" * 60,
            f"Timestamp: {self.timestamp}",
            f"File ID: {self.file_id}",
            f"Window: t={self.window_indices[0]} to {self.window_indices[1]}",
            "",
            "PREDICTION",
            "-" * 40,
            f"Anomaly Score: {self.anomaly_score:.4f}",
            f"Threshold: {self.threshold:.4f}",
            f"Status: {'ANOMALY DETECTED' if self.is_anomaly else 'Normal'}",
            "",
        ]
        
        if self.attribution_summary:
            lines.extend([
                "SENSOR ATTRIBUTION",
                "-" * 40,
            ])
            for sensor, score in self.attribution_summary.top_sensors:
                lines.append(f"  {sensor}: {score:.4f}")
            lines.append("")
        
        if self.expert_contributions:
            lines.extend([
                "EXPERT CONTRIBUTIONS",
                "-" * 40,
            ])
            for ec in self.expert_contributions:
                lines.append(
                    f"  Expert {ec.expert_id} ({ec.expert_name}): "
                    f"prob={ec.activation_probability:.3f}, "
                    f"weight={ec.contribution_weight:.3f}"
                )
            lines.append("")
        
        if self.router_decision:
            lines.extend([
                "ROUTER DECISION",
                "-" * 40,
                f"Uncertainty: {self.router_decision.uncertainty_score:.4f}",
                f"Selected Experts: {self.router_decision.selected_experts}",
                "",
            ])
        
        if self.score_components:
            lines.extend([
                "SCORE COMPONENTS",
                "-" * 40,
            ])
            for name, value in self.score_components.items():
                lines.append(f"  {name}: {value:.4f}")
            lines.append("")
        
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExplanationReport":
        """Create report from dictionary."""
        attr_summary = None
        if "attribution_summary" in data:
            attr_data = data["attribution_summary"]
            attr_summary = AttributionSummary(
                sensor_names=attr_data["sensor_names"],
                attribution_scores=attr_data["attribution_scores"],
                top_sensors=[tuple(s) for s in attr_data["top_sensors"]],
                timestep_range=tuple(attr_data["timestep_range"]),
                prediction_type=attr_data["prediction_type"],
            )
        
        expert_contrs = []
        if "expert_contributions" in data:
            for ec_data in data["expert_contributions"]:
                expert_contrs.append(ExpertContribution(
                    expert_id=ec_data["expert_id"],
                    expert_name=ec_data["expert_name"],
                    activation_probability=ec_data["activation_probability"],
                    nll_score=ec_data["nll_score"],
                    contribution_weight=ec_data["contribution_weight"],
                ))
        
        router_dec = None
        if "router_decision" in data:
            rd_data = data["router_decision"]
            router_dec = RouterDecision(
                macro_class_probs=np.array(rd_data["macro_class_probs"]),
                expert_probs=np.array(rd_data["expert_probs"]),
                selected_experts=rd_data["selected_experts"],
                uncertainty_score=rd_data["uncertainty_score"],
                is_hierarchical=rd_data["is_hierarchical"],
            )
        
        return cls(
            timestamp=data["timestamp"],
            file_id=data["file_id"],
            window_indices=tuple(data["window_indices"]),
            anomaly_score=data["anomaly_score"],
            threshold=data["threshold"],
            is_anomaly=data["is_anomaly"],
            attribution_summary=attr_summary,
            expert_contributions=expert_contrs,
            router_decision=router_dec,
            score_components=data.get("score_components"),
        )


def generate_explanation_report(
    anomaly_score: float,
    threshold: float,
    attribution_scores: Dict[str, float],
    sensor_names: List[str],
    expert_probs: np.ndarray,
    expert_nlls: np.ndarray,
    expert_names: List[str],
    router_uncertainty: float,
    selected_experts: List[int],
    file_id: str,
    window_start: int,
    window_end: int,
    timestamp: Optional[str] = None,
    score_components: Optional[Dict[str, float]] = None,
) -> ExplanationReport:
    """
    Generate a complete explanation report.
    
    Args:
        anomaly_score: Final anomaly score.
        threshold: Decision threshold.
        attribution_scores: Sensor attribution scores.
        sensor_names: Names of sensor channels.
        expert_probs: Expert activation probabilities.
        expert_nlls: Expert NLL scores.
        expert_names: Names of experts.
        router_uncertainty: Router uncertainty score.
        selected_experts: Indices of selected experts.
        file_id: Source file identifier.
        window_start: Window start index.
        window_end: Window end index.
        timestamp: Report timestamp (auto-generated if None).
        score_components: Individual score components.
    
    Returns:
        Complete ExplanationReport object.
    """
    from datetime import datetime
    
    if timestamp is None:
        timestamp = datetime.now().isoformat()
    
    # Create attribution summary
    sorted_sensors = sorted(
        attribution_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    top_sensors = [(name, score) for name, score in sorted_sensors[:5]]
    
    attribution_summary = AttributionSummary(
        sensor_names=sensor_names,
        attribution_scores=attribution_scores,
        top_sensors=top_sensors,
        timestep_range=(window_start, window_end),
        prediction_type="anomaly" if anomaly_score > threshold else "normal",
    )
    
    # Create expert contributions
    expert_contributions = []
    for i, (prob, nll) in enumerate(zip(expert_probs, expert_nlls)):
        expert_contributions.append(ExpertContribution(
            expert_id=i,
            expert_name=expert_names[i],
            activation_probability=float(prob),
            nll_score=float(nll),
            contribution_weight=float(prob * (1.0 / (1.0 + nll))),
        ))
    
    # Sort by contribution weight
    expert_contributions.sort(key=lambda x: x.contribution_weight, reverse=True)
    
    # Create router decision
    router_decision = RouterDecision(
        macro_class_probs=np.zeros(4),  # Placeholder
        expert_probs=expert_probs,
        selected_experts=selected_experts,
        uncertainty_score=router_uncertainty,
        is_hierarchical=True,
    )
    
    return ExplanationReport(
        timestamp=timestamp,
        file_id=file_id,
        window_indices=(window_start, window_end),
        anomaly_score=anomaly_score,
        threshold=threshold,
        is_anomaly=anomaly_score > threshold,
        attribution_summary=attribution_summary,
        expert_contributions=expert_contributions,
        router_decision=router_decision,
        score_components=score_components,
    )
