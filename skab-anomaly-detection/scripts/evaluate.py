#!/usr/bin/env python3
"""
Evaluation script for HMA-JEPA-MoS anomaly detection.

Usage:
    python scripts/evaluate.py --checkpoint outputs/best_model.pt \
                               --data data/processed \
                               --output outputs/evaluation

This script computes all evaluation metrics including:
- Point-wise: F1, Precision, Recall, AUROC, AUPRC, FAR, MAR
- Event-level: Range-based F1, Detection delay
- NAB scores: Standard, Low-FP, Low-FN
- Bootstrap confidence intervals
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
import sys
sys.path.insert(0, str(project_root))

from src.data.loader import SKABLoader
from src.data.normalizer import PerFileNormalizer
from src.data.windowing import SlidingWindowGenerator
from src.models.encoder import CHARMJPAEncoder
from src.models.jepa import JEPAPredictor, EMATargetEncoder
from src.models.experts import MixtureOfSpecialists
from src.models.router import HierarchicalMemoryRouter
from src.models.anomaly_score import CalibratedAnomalyScorer
from src.evaluation.metrics import (
    compute_point_metrics,
    compute_range_based_f1,
    compute_detection_delays,
    compute_nab_score,
    bootstrap_confidence_interval,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    """Load model checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    logger.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    logger.info(f"Validation loss: {checkpoint.get('val_loss', 'N/A')}")
    
    return checkpoint


def build_model_from_checkpoint(
    checkpoint: Dict[str, Any],
    config: Dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    """Build complete model from checkpoint."""
    # Extract model configs
    model_cfg = config.get("model", {})
    
    # Build encoder
    encoder = CHARMJEPACoder(
        input_channels=model_cfg.get("input_channels", 8),
        hidden_dim=model_cfg.get("encoder", {}).get("hidden_dim", 64),
        latent_dim=model_cfg.get("latent_dim", 64),
        latent_seq_len=model_cfg.get("latent_seq_len", 16),
    )
    
    # Build experts
    experts = MixtureOfSpecialists(
        latent_dim=model_cfg.get("latent_dim", 64),
        context_len=model_cfg.get("jepa", {}).get("context_len", 12),
        num_experts=model_cfg.get("experts", {}).get("num_experts", 6),
        cnn_hidden=model_cfg.get("experts", {}).get("cnn_hidden", 128),
        lstm_hidden=model_cfg.get("experts", {}).get("lstm_hidden", 128),
        lstm_layers=model_cfg.get("experts", {}).get("lstm_layers", 2),
    )
    
    # Build router
    router = HierarchicalMemoryRouter(
        latent_dim=model_cfg.get("latent_dim", 64),
        latent_seq_len=model_cfg.get("latent_seq_len", 16),
        gru_hidden=model_cfg.get("router", {}).get("gru_hidden", 128),
        num_experts=model_cfg.get("num_experts", 6),
        num_macro_classes=model_cfg.get("num_macro_classes", 4),
    )
    
    # Build scorer
    scorer = CalibratedAnomalyScorer(
        num_experts=model_cfg.get("num_experts", 6),
        weights=model_cfg.get("scorer", {}).get("weights", {}),
    )
    
    # Load state dicts
    if "encoder_state_dict" in checkpoint:
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
    if "experts_state_dict" in checkpoint:
        experts.load_state_dict(checkpoint["experts_state_dict"])
    if "router_state_dict" in checkpoint:
        router.load_state_dict(checkpoint["router_state_dict"])
    if "scorer_state_dict" in checkpoint:
        scorer.load_state_dict(checkpoint["scorer_state_dict"])
    
    # Move to device
    encoder.to(device).eval()
    experts.to(device).eval()
    router.to(device).eval()
    scorer.to(device).eval()
    
    return encoder, experts, router, scorer


def run_evaluation(
    encoder: torch.nn.Module,
    experts: torch.nn.Module,
    router: torch.nn.Module,
    scorer: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Run full evaluation on dataset."""
    all_predictions = []
    all_labels = []
    all_scores = []
    all_file_ids = []
    all_window_starts = []
    
    expert_usage = np.zeros(experts.num_experts)
    
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, dict):
                x = batch["window"].to(device)
                y = batch["label"].to(device)
                file_ids = batch.get("file_id", ["unknown"] * len(x))
                starts = batch.get("start_idx", [0] * len(x))
            else:
                x = batch[0].to(device)
                y = batch[1].to(device)
                file_ids = ["unknown"] * len(x)
                starts = [0] * len(x)
            
            # Forward pass
            Z = encoder(x)
            Z_c = Z[:, :12, :]
            
            # Get expert predictions
            expert_outputs = experts(Z_c)
            
            # Get router routing
            router_out = router(Z)
            expert_probs = router_out["expert_probs"]
            
            # Compute anomaly score
            score_inputs = {
                "expert_nlls": expert_outputs["nll"],
                "expert_probs": expert_probs,
            }
            scores = scorer(score_inputs)["anomaly_score"]
            
            # Convert to binary predictions
            preds = (scores > threshold).float()
            
            # Collect results
            all_scores.extend(scores.cpu().numpy())
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_file_ids.extend(file_ids)
            all_window_starts.extend(starts)
            
            # Track expert usage
            selected_experts = expert_probs.argmax(dim=1).cpu().numpy()
            for exp_id in selected_experts:
                expert_usage[exp_id] += 1
    
    # Normalize expert usage
    expert_usage = expert_usage / expert_usage.sum()
    
    # Convert to arrays
    scores = np.array(all_scores)
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    
    return {
        "scores": scores,
        "predictions": predictions,
        "labels": labels,
        "file_ids": all_file_ids,
        "window_starts": all_window_starts,
        "expert_usage": expert_usage,
    }


def main() -> None:
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate HMA-JEPA-MoS model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Directory with processed data"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/evaluation.yaml",
        help="Path to evaluation config"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/evaluation",
        help="Output directory for results"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold (uses calibrated value if None)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (auto, cuda, cpu)"
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Compute bootstrap confidence intervals"
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap iterations"
    )
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}
        logger.warning(f"Config file not found: {config_path}, using defaults")
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path)
    
    # Build model
    encoder, experts, router, scorer = build_model_from_checkpoint(
        checkpoint, config, device
    )
    
    # Load test data
    logger.info("Loading test data...")
    data_dir = Path(args.data_dir)
    
    # TODO: Implement proper data loading from processed files
    # For now, create placeholder
    logger.warning("Data loading pipeline needs implementation")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run evaluation
    logger.info("Running evaluation...")
    
    # Placeholder results
    results = {
        "timestamp": datetime.now().isoformat(),
        "checkpoint": str(checkpoint_path),
        "threshold": args.threshold or checkpoint.get("calibrated_threshold", 0.5),
        "metrics": {},
        "expert_usage": [],
    }
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {results_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Threshold: {results['threshold']}")
    print("-" * 60)
    print("Metrics will be computed when data pipeline is complete")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
