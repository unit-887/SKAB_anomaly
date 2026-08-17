"""FastAPI inference service for anomaly detection.

Provides REST API endpoints for real-time anomaly detection
on streaming sensor data.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.encoder import CHARMJEPAEncoder
from src.models.experts import MixtureOfSpecialists
from src.models.router import HierarchicalMemoryRouter
from src.models.anomaly_score import CalibratedAnomalyScorer
from src.serving.window_buffer import WindowBuffer

logger = logging.getLogger(__name__)


# =============================================================================
# Pydantic Schemas
# =============================================================================

class SensorReading(BaseModel):
    """Single sensor reading."""
    timestamp: str
    Accelerometer1RMS: float
    Accelerometer2RMS: float
    Current: float
    Pressure: float
    Temperature: float
    Thermocouple: float
    Voltage: float
    VolumeFlowRateRMS: float


class PredictRequest(BaseModel):
    """Request schema for prediction endpoint."""
    readings: List[SensorReading] = Field(
        ..., min_length=1, max_length=100,
        description="List of sensor readings"
    )
    file_id: Optional[str] = Field(None, description="Optional file ID for normalization")


class PredictResponse(BaseModel):
    """Response schema for prediction endpoint."""
    predictions: List[Dict[str, Any]]
    anomaly_detected: bool
    max_score: float
    explanation: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str
    timestamp: str


class ExplainRequest(BaseModel):
    """Request for explanation endpoint."""
    reading: SensorReading
    window_index: int = -1  # -1 means latest


class ExplainResponse(BaseModel):
    """Explanation response."""
    anomaly_score: float
    is_anomaly: bool
    top_expert: int
    sensor_contributions: List[Dict[str, float]]
    uncertainty: float


# =============================================================================
# Global State
# =============================================================================

model_state: Dict[str, Any] = {
    "encoder": None,
    "experts": None,
    "router": None,
    "scorer": None,
    "window_buffer": None,
    "device": None,
    "config": None,
    "normal_stats": None,
}


# =============================================================================
# Model Loading
# =============================================================================

def load_model(checkpoint_path: str, config_path: str) -> None:
    """Load trained model from checkpoint."""
    logger.info(f"Loading model from {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_config = config.get("model", {})

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Initialize models
    encoder = CHARMJEPAEncoder(
        input_channels=8,
        hidden_dim=model_config.get("hidden_dim", 64),
        latent_dim=model_config.get("latent_dim", 64),
        latent_length=model_config.get("latent_length", 16),
    )

    experts = MixtureOfSpecialists(
        num_experts=model_config.get("num_experts", 6),
        latent_dim=model_config.get("latent_dim", 64),
        hidden_dim=model_config.get("expert_hidden", 128),
        lstm_layers=model_config.get("lstm_layers", 2),
        dropout=model_config.get("dropout", 0.2),
        context_length=12,
        target_length=4,
    )

    router = HierarchicalMemoryRouter(
        latent_dim=model_config.get("latent_dim", 64),
        hidden_dim=model_config.get("router_hidden", 128),
        num_macros=model_config.get("num_macros", 4),
        num_experts=model_config.get("num_experts", 6),
    )

    scorer = CalibratedAnomalyScorer(
        num_experts=model_config.get("num_experts", 6),
        latent_dim=model_config.get("latent_dim", 64),
    )

    # Load state dicts
    if "encoder" in checkpoint:
        encoder.load_state_dict(checkpoint["encoder"])
    if "experts" in checkpoint:
        experts.load_state_dict(checkpoint["experts"])
    if "router" in checkpoint:
        router.load_state_dict(checkpoint["router"])
    if "scorer" in checkpoint:
        scorer.load_state_dict(checkpoint["scorer"])

    # Set to eval mode
    encoder.eval()
    experts.eval()
    router.eval()
    scorer.eval()

    # Initialize window buffer
    window_size = config.get("data", {}).get("window_size", 64)
    window_buffer = WindowBuffer(window_size=window_size)

    # Store in global state
    model_state["encoder"] = encoder
    model_state["experts"] = experts
    model_state["router"] = router
    model_state["scorer"] = scorer
    model_state["window_buffer"] = window_buffer
    model_state["device"] = device
    model_state["config"] = config

    logger.info("Model loaded successfully")


# =============================================================================
# Inference Functions
# =============================================================================

@torch.no_grad()
def compute_anomaly_score(windows: torch.Tensor) -> Dict[str, Any]:
    """Compute anomaly scores for windows.

    Args:
        windows: Tensor of shape (B, T, F).

    Returns:
        Dictionary with scores and metadata.
    """
    device = model_state["device"]
    encoder = model_state["encoder"]
    experts = model_state["experts"]
    router = model_state["router"]
    scorer = model_state["scorer"]

    windows = windows.to(device)
    B = windows.shape[0]

    # Encode
    Z = encoder(windows)  # B x L x d
    Z_c = Z[:, :12, :]
    Z_t = Z[:, 12:, :]

    # Expert NLLs
    nlls = []
    for k in range(experts.num_experts):
        mu_k, logvar_k = experts.experts[k](Z_c)
        var_k = torch.clamp(torch.exp(logvar_k), min=1e-6)
        diff = (Z_t - mu_k) ** 2
        nll_k = 0.5 * (logvar_k + diff / var_k)
        nll_k = nll_k.view(B, -1).sum(dim=1)
        nlls.append(nll_k)

    nlls = torch.stack(nlls, dim=1)  # B x K

    # Router outputs
    macro_logits, expert_logits, uncertainty = router(Z)
    expert_probs = torch.softmax(expert_logits, dim=-1)

    # Compute score components
    normal_nll = nlls[:, 0]
    fault_nlls = nlls[:, 1:]
    min_fault_nll = fault_nlls.min(dim=1).values
    fault_evidence = torch.clamp(normal_nll - min_fault_nll, min=0)

    router_fault_prob = 1 - expert_probs[:, 0]
    mahalanobis = torch.norm(Z.view(B, -1), dim=-1)

    # Combine scores
    weights = scorer.weights
    combined_score = (
        weights["beta1"] * normal_nll +
        weights["beta2"] * fault_evidence +
        weights["beta3"] * router_fault_prob +
        weights["beta4"] * uncertainty.squeeze(-1) +
        weights["beta5"] * mahalanobis
    )

    # Normalize (using stored stats if available)
    if model_state.get("score_min") is not None:
        s_min = model_state["score_min"]
        s_max = model_state["score_max"]
        if s_max > s_min:
            combined_score = (combined_score - s_min) / (s_max - s_min)

    # Threshold
    threshold = scorer.threshold
    predictions = (combined_score >= threshold).float()

    # Get top expert
    top_experts = expert_probs.argmax(dim=1)

    return {
        "scores": combined_score.cpu().numpy(),
        "predictions": predictions.cpu().numpy(),
        "expert_probs": expert_probs.cpu().numpy(),
        "uncertainty": uncertainty.squeeze(-1).cpu().numpy(),
        "top_experts": top_experts.cpu().numpy(),
        "nlls": nlls.cpu().numpy(),
    }


# =============================================================================
# FastAPI Application
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    checkpoint_path = Path(app.state.checkpoint_path)
    config_path = Path(app.state.config_path)

    if checkpoint_path.exists():
        load_model(str(checkpoint_path), str(config_path))

    yield

    # Shutdown
    logger.info("Shutting down service")


app = FastAPI(
    title="SKAB Anomaly Detection Service",
    description="HMA-JEPA-MoS based industrial anomaly detection",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model_loaded = model_state["encoder"] is not None
    device = str(model_state["device"]) if model_state["device"] else "none"

    return HealthResponse(
        status="healthy" if model_loaded else "starting",
        model_loaded=model_loaded,
        device=device,
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict anomalies for sensor readings.

    Accepts a batch of sensor readings and returns anomaly predictions.
    Maintains a sliding window buffer for temporal context.
    """
    if model_state["encoder"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert readings to numpy array
        readings = request.readings
        sensor_names = [
            "Accelerometer1RMS", "Accelerometer2RMS", "Current",
            "Pressure", "Temperature", "Thermocouple",
            "Voltage", "VolumeFlowRateRMS"
        ]

        data = np.array([
            [getattr(r, name) for name in sensor_names]
            for r in readings
        ])

        # Add to window buffer
        window_buffer = model_state["window_buffer"]
        windows = window_buffer.add_readings(data)

        if windows is None or len(windows) == 0:
            # Not enough data yet
            return PredictResponse(
                predictions=[],
                anomaly_detected=False,
                max_score=0.0,
                explanation={"message": "Insufficient data for window"},
            )

        # Convert to tensor
        windows_tensor = torch.FloatTensor(windows).unsqueeze(0)  # 1 x B x T x F

        # Reshape for batch processing
        B, T, F = windows.shape
        windows_tensor = windows_tensor.reshape(-1, T, F)

        # Compute scores
        results = compute_anomaly_score(windows_tensor)

        # Format predictions
        predictions = []
        for i in range(len(results["scores"])):
            predictions.append({
                "window_index": i,
                "anomaly_score": float(results["scores"][i]),
                "is_anomaly": bool(results["predictions"][i]),
                "top_expert": int(results["top_experts"][i]),
                "uncertainty": float(results["uncertainty"][i]),
            })

        max_score = float(max(results["scores"]))
        anomaly_detected = any(results["predictions"])

        return PredictResponse(
            predictions=predictions,
            anomaly_detected=anomaly_detected,
            max_score=max_score,
            explanation={
                "windows_processed": len(predictions),
                "fault_type_id": int(results["top_experts"][-1]) if predictions else None,
            },
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplainResponse)
async def explain(request: ExplainRequest):
    """Get explanation for a specific reading."""
    if model_state["encoder"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        sensor_names = [
            "Accelerometer1RMS", "Accelerometer2RMS", "Current",
            "Pressure", "Temperature", "Thermocouple",
            "Voltage", "VolumeFlowRateRMS"
        ]

        reading_vec = np.array([getattr(request.reading, name) for name in sensor_names])

        # Get current window from buffer
        window_buffer = model_state["window_buffer"]
        window = window_buffer.get_window(request.window_index)

        if window is None:
            # Use reading as single-point window (degraded mode)
            window = reading_vec.reshape(1, 8).repeat(64, axis=0)

        # Convert to tensor
        window_tensor = torch.FloatTensor(window).unsqueeze(0)

        # Compute scores
        results = compute_anomaly_score(window_tensor)

        # Simple sensor contribution (based on deviation from normal)
        # In production, use Integrated Gradients
        sensor_contributions = []
        for i, name in enumerate(sensor_names):
            contrib = abs(reading_vec[i])  # Simplified
            sensor_contributions.append({"sensor": name, "contribution": float(contrib)})

        return ExplainResponse(
            anomaly_score=float(results["scores"][0]),
            is_anomaly=bool(results["predictions"][0]),
            top_expert=int(results["top_experts"][0]),
            sensor_contributions=sensor_contributions,
            uncertainty=float(results["uncertainty"][0]),
        )

    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics():
    """Get service metrics."""
    return {
        "model_loaded": model_state["encoder"] is not None,
        "device": str(model_state["device"]) if model_state["device"] else None,
        "window_size": model_state["window_buffer"].window_size if model_state["window_buffer"] else None,
    }


def main():
    """Run the FastAPI server."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run anomaly detection service")
    parser.add_argument("--checkpoint", type=str, default="outputs/final_model.pt")
    parser.add_argument("--config", type=str, default="configs/training.yaml")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    app.state.checkpoint_path = args.checkpoint
    app.state.config_path = args.config

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
