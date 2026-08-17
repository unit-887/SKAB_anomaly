"""
Drift detection and monitoring for production deployment.

This module monitors:
- Data drift (input distribution changes)
- Latent drift (encoder output distribution)
- Router drift (expert selection pattern changes)
- Alarm quality (false alarm rate over time)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path
import json
from datetime import datetime


@dataclass
class DriftMetrics:
    """Metrics for detecting distribution drift."""
    
    wasserstein_distance: float
    ks_statistic: float
    ks_pvalue: float
    psi: float
    mean_shift: float
    variance_ratio: float
    
    def is_drifted(
        self,
        wasserstein_threshold: float = 0.5,
        ks_threshold: float = 0.1,
        psi_threshold: float = 0.2,
    ) -> bool:
        """Check if drift is detected based on thresholds."""
        return (
            self.wasserstein_distance > wasserstein_threshold or
            self.ks_statistic > ks_threshold or
            self.psi > psi_threshold
        )
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "wasserstein_distance": self.wasserstein_distance,
            "ks_statistic": self.ks_statistic,
            "ks_pvalue": self.ks_pvalue,
            "psi": self.psi,
            "mean_shift": self.mean_shift,
            "variance_ratio": self.variance_ratio,
        }


@dataclass
class MonitoringReport:
    """Comprehensive monitoring report."""
    
    timestamp: str
    window_start: int
    window_end: int
    data_drift: Optional[Dict[str, DriftMetrics]] = None
    latent_drift: Optional[Dict[str, DriftMetrics]] = None
    router_drift: Optional[DriftMetrics] = None
    total_alarms: int = 0
    true_alarms: int = 0
    false_alarms: int = 0
    missed_alarms: int = 0
    current_far: float = 0.0
    current_mar: float = 0.0
    expert_usage: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "data_drift": (
                {k: v.to_dict() for k, v in self.data_drift.items()}
                if self.data_drift else None
            ),
            "latent_drift": (
                {k: v.to_dict() for k, v in self.latent_drift.items()}
                if self.latent_drift else None
            ),
            "router_drift": self.router_drift.to_dict() if self.router_drift else None,
            "total_alarms": self.total_alarms,
            "true_alarms": self.true_alarms,
            "false_alarms": self.false_alarms,
            "missed_alarms": self.missed_alarms,
            "current_far": self.current_far,
            "current_mar": self.current_mar,
            "expert_usage": (
                self.expert_usage.tolist() if self.expert_usage is not None else None
            ),
        }
    
    def save(self, filepath: Path) -> None:
        """Save report to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class DriftDetector:
    """Statistical drift detector using multiple metrics."""
    
    def __init__(
        self,
        reference_data: np.ndarray,
        window_size: int = 1000,
        sensor_names: Optional[List[str]] = None,
    ) -> None:
        self.reference_data = reference_data
        self.window_size = window_size
        self.sensor_names = sensor_names or [f"sensor_{i}" for i in range(reference_data.shape[1])]
        
        self.ref_mean = reference_data.mean(axis=0)
        self.ref_std = reference_data.std(axis=0) + 1e-8
        self.ref_min = reference_data.min(axis=0)
        self.ref_max = reference_data.max(axis=0)
        self.n_bins = 20
    
    def compute_wasserstein_distance(
        self, reference: np.ndarray, current: np.ndarray,
    ) -> float:
        """Compute 1D Wasserstein distance between distributions."""
        from scipy import stats
        distances = []
        for i in range(reference.shape[1]):
            dist = stats.wasserstein_distance(reference[:, i], current[:, i])
            distances.append(dist)
        return float(np.mean(distances))
    
    def compute_ks_test(
        self, reference: np.ndarray, current: np.ndarray,
    ) -> Tuple[float, float]:
        """Compute Kolmogorov-Smirnov test statistic."""
        from scipy import stats
        statistics = []
        pvalues = []
        for i in range(reference.shape[1]):
            stat, pval = stats.ks_2samp(reference[:, i], current[:, i])
            statistics.append(stat)
            pvalues.append(pval)
        return float(np.max(statistics)), float(np.min(pvalues))
    
    def compute_psi(
        self, reference: np.ndarray, current: np.ndarray, n_bins: int = 20,
    ) -> float:
        """Compute Population Stability Index (PSI)."""
        psi_values = []
        for i in range(reference.shape[1]):
            ref_hist, _ = np.histogram(reference[:, i], bins=n_bins, range=(self.ref_min[i], self.ref_max[i]))
            curr_hist, _ = np.histogram(current[:, i], bins=n_bins, range=(self.ref_min[i], self.ref_max[i]))
            ref_pct = (ref_hist + 1) / (ref_hist.sum() + n_bins)
            curr_pct = (curr_hist + 1) / (curr_hist.sum() + n_bins)
            psi = np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct))
            psi_values.append(psi)
        return float(np.mean(psi_values))
    
    def detect(self, current_data: np.ndarray) -> DriftMetrics:
        """Detect drift between reference and current data."""
        if len(current_data) < 30:
            raise ValueError("Need at least 30 samples for drift detection")
        
        if len(current_data) > self.window_size:
            indices = np.random.choice(len(current_data), self.window_size, replace=False)
            current_data = current_data[indices]
        
        wasserstein = self.compute_wasserstein_distance(self.reference_data, current_data)
        ks_stat, ks_pval = self.compute_ks_test(self.reference_data, current_data)
        psi = self.compute_psi(self.reference_data, current_data)
        mean_shift = np.abs(current_data.mean(axis=0) - self.ref_mean).mean() / self.ref_std.mean()
        var_ratio = (current_data.var(axis=0) / (self.ref_std ** 2)).mean()
        
        return DriftMetrics(
            wasserstein_distance=wasserstein,
            ks_statistic=ks_stat,
            ks_pvalue=ks_pval,
            psi=psi,
            mean_shift=mean_shift,
            variance_ratio=var_ratio,
        )
    
    def detect_per_feature(self, current_data: np.ndarray) -> Dict[str, DriftMetrics]:
        """Detect drift for each feature separately."""
        results = {}
        for i, name in enumerate(self.sensor_names):
            ref_feat = self.reference_data[:, i:i+1]
            curr_feat = current_data[:, i:i+1]
            wasserstein = self.compute_wasserstein_distance(ref_feat, curr_feat)
            ks_stat, ks_pval = self.compute_ks_test(ref_feat, curr_feat)
            psi = self.compute_psi(ref_feat, curr_feat)
            mean_shift = abs(curr_feat.mean() - self.ref_mean[i]) / self.ref_std[i]
            var_ratio = curr_feat.var() / (self.ref_std[i] ** 2)
            results[name] = DriftMetrics(
                wasserstein_distance=wasserstein,
                ks_statistic=ks_stat,
                ks_pvalue=ks_pval,
                psi=psi,
                mean_shift=mean_shift,
                variance_ratio=var_ratio,
            )
        return results


class ProductionMonitor:
    """Production monitoring system for anomaly detection service."""
    
    def __init__(
        self,
        reference_data: np.ndarray,
        reference_latents: Optional[np.ndarray] = None,
        reference_router_probs: Optional[np.ndarray] = None,
        sensor_names: Optional[List[str]] = None,
        expert_names: Optional[List[str]] = None,
        output_dir: str = "outputs/monitoring",
    ) -> None:
        self.data_detector = DriftDetector(reference_data, sensor_names=sensor_names)
        self.latent_detector = DriftDetector(reference_latents) if reference_latents is not None else None
        self.router_reference = reference_router_probs
        self.sensor_names = sensor_names
        self.expert_names = expert_names or [f"expert_{i}" for i in range(6)]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.alarm_history: List[Tuple[bool, bool]] = []
    
    def record_alarm(self, predicted: bool, actual: bool) -> None:
        """Record an alarm prediction and ground truth."""
        self.alarm_history.append((predicted, actual))
    
    def compute_alarm_metrics(self, window_size: int = 1000) -> Tuple[float, float]:
        """Compute false alarm rate and missed alarm rate."""
        if len(self.alarm_history) < 10:
            return 0.0, 0.0
        recent = self.alarm_history[-window_size:]
        tp = sum(1 for p, a in recent if p and a)
        fp = sum(1 for p, a in recent if p and not a)
        tn = sum(1 for p, a in recent if not p and not a)
        fn = sum(1 for p, a in recent if not p and a)
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        mar = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        return far, mar
    
    def generate_report(
        self, current_data: np.ndarray,
        current_latents: Optional[np.ndarray] = None,
        current_router_probs: Optional[np.ndarray] = None,
        window_start: int = 0, window_end: int = 0,
    ) -> MonitoringReport:
        """Generate comprehensive monitoring report."""
        timestamp = datetime.now().isoformat()
        data_drift = self.data_detector.detect_per_feature(current_data)
        latent_drift = None
        if self.latent_detector is not None and current_latents is not None:
            latent_drift = {"latent": self.latent_detector.detect(current_latents)}
        router_drift = None
        if self.router_reference is not None and current_router_probs is not None:
            router_drift = self.data_detector.detect(self.router_reference, current_router_probs)
        far, mar = self.compute_alarm_metrics()
        total = len(self.alarm_history)
        true_alarms = sum(1 for p, a in self.alarm_history if p and a)
        false_alarms = sum(1 for p, a in self.alarm_history if p and not a)
        missed_alarms = sum(1 for p, a in self.alarm_history if not p and a)
        
        return MonitoringReport(
            timestamp=timestamp,
            window_start=window_start,
            window_end=window_end,
            data_drift=data_drift,
            latent_drift=latent_drift,
            router_drift=router_drift,
            total_alarms=total,
            true_alarms=true_alarms,
            false_alarms=false_alarms,
            missed_alarms=missed_alarms,
            current_far=far,
            current_mar=mar,
        )
    
    def check_and_alert(
        self, current_data: np.ndarray,
        data_threshold: float = 0.2, latent_threshold: float = 0.3,
    ) -> List[str]:
        """Check for drift and generate alerts."""
        alerts = []
        data_drift = self.data_detector.detect(current_data)
        if data_drift.psi > data_threshold:
            alerts.append(f"DATA DRIFT DETECTED: PSI={data_drift.psi:.3f} (threshold={data_threshold})")
        return alerts
