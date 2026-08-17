#!/usr/bin/env python3
"""
Phase 4: Evaluate on Blind Test Set.

Usage:
    python scripts/evaluate.py --checkpoint ./checkpoints/phase3_complete.pt --data_dir ./data_raw

Computes SKAB benchmark metrics:
- Per-series F1 score (Primary metric)
- AUC-ROC
- AUC-PR
- NAB Score (optional)

Thresholds are calibrated ONLY on validation set, never on test set.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import matplotlib.pyplot as plt

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.dataset import SlidingWindowDataset
from data.preprocessing import load_skab_directory
from models.encoder import CHARMJEPAAEncoder
from models.experts import MixtureOfAgents
from models.router import MemoryAugmentedJEPAMoA
from models.full_system import MemoryAugmentedJEPAMoA
from utils.metrics import compute_per_series_f1 as compute_metrics, compute_auc_roc, compute_auc_pr, compute_nab_score, find_optimal_threshold
from utils.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate on Blind Test Set")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Phase 3 complete checkpoint")
    parser.add_argument("--data_dir", type=str, default="./data_raw", help="Raw data directory")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default="./results", help="Results output directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--plot", action="store_true", help="Generate visualization plots")
    return parser.parse_args()


def get_device(device_str: str) -> torch.device:
    """Automatically select best available device."""
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_str)


@torch.no_grad()
def get_predictions(system: MemoryAugmentedJEPAMoA,
                    data_loader: DataLoader,
                    device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get anomaly scores and labels for all samples.
    
    Returns:
        Tuple of (anomaly_scores, labels, uncertainties)
    """
    system.eval()
    
    all_scores = []
    all_labels = []
    all_uncertainties = []
    
    for batch in tqdm(data_loader, desc="Evaluating"):
        x = batch['data'].to(device)
        labels = batch.get('labels', torch.zeros(x.size(0))).to(device)
        
        # Forward pass
        anomaly_scores, expert_probs, uncertainty, latent = system(x)
        
        # Aggregate scores per sample (mean over sequence dimension if present)
        if len(anomaly_scores.shape) > 1:
            scores_agg = anomaly_scores.mean(dim=-1)
        else:
            scores_agg = anomaly_scores
        
        if len(uncertainty.shape) > 1:
            unc_agg = uncertainty.mean(dim=-1)
        else:
            unc_agg = uncertainty
        
        all_scores.append(scores_agg.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_uncertainties.append(unc_agg.cpu().numpy())
    
    return (
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_uncertainties, axis=0)
    )


def evaluate_file_level(system: MemoryAugmentedJEPAMoA,
                        processed_data: Dict,
                        test_files: List[str],
                        config: Config,
                        device: torch.device,
                        optimal_threshold: float) -> Dict[str, Dict]:
    """
    Evaluate at file level (per-series F1 as per SKAB protocol).
    
    For each test file:
    1. Generate window-level predictions
    2. Aggregate to point-level
    3. Compute F1, AUC-ROC, AUC-PR
    """
    results = {}
    
    for file_name in test_files:
        if file_name not in processed_data:
            continue
        
        data, meta = processed_data[file_name]
        
        # Create dataset for this single file
        dataset = SlidingWindowDataset(
            processed_data={file_name: (data, meta)},
            file_list=[file_name],
            sequence_length=config.data.sequence_length,
            stride=1,  # Use stride=1 for dense evaluation
            mode='test'
        )
        
        if len(dataset) == 0:
            continue
        
        loader = DataLoader(dataset, batch_size=config.data.batch_size, shuffle=False)
        
        # Get predictions
        scores, labels, uncertainties = get_predictions(system, loader, device)
        
        # Map window predictions back to original time series
        # Each window covers [t, t+sequence_length)
        original_length = meta['original_length']
        point_scores = np.zeros(original_length)
        point_counts = np.zeros(original_length)
        point_labels = np.zeros(original_length)
        
        for i, batch in enumerate(loader):
            start_idx = i * config.data.stride
            end_idx = min(start_idx + config.data.sequence_length, original_length)
            
            # Accumulate scores for overlapping windows
            for j in range(start_idx, end_idx):
                if j < original_length:
                    point_scores[j] += scores[i]
                    point_counts[j] += 1
                    if j < len(labels):
                        point_labels[j] = max(point_labels[j], labels[i])
        
        # Average overlapping predictions
        point_counts[point_counts == 0] = 1
        point_scores /= point_counts
        
        # Apply threshold
        predictions = (point_scores > optimal_threshold).astype(int)
        
        # Compute metrics
        metrics = compute_metrics(point_labels, predictions, point_scores)
        
        results[file_name] = {
            'f1': metrics['f1'],
            'auc_roc': metrics['auc_roc'],
            'auc_pr': metrics['auc_pr'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'num_points': original_length,
            'num_anomalies': int(point_labels.sum())
        }
        
        print(f"  File: {file_name:30s} | F1={metrics['f1']:.4f} | AUC-ROC={metrics['auc_roc']:.4f} | AUC-PR={metrics['auc_pr']:.4f}")
    
    return results


def main():
    args = parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    config = Config.from_dict(config_dict)
    
    # Setup directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Load complete system checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"\nLoading full system from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Reconstruct models
    input_dim = checkpoint.get('input_dim', config.model.encoder.input_dim)
    config.model.encoder.input_dim = input_dim
    
    encoder = CHARMJEPAAEncoder(
        input_dim=config.model.encoder.input_dim,
        latent_dim=config.model.encoder.latent_dim,
        hidden_dim=config.model.encoder.hidden_dim,
        num_layers=config.model.encoder.num_layers,
        dropout=config.model.encoder.dropout,
        ema_decay=config.model.encoder.ema_decay,
        mask_ratio=config.model.encoder.mask_ratio
    )
    
    moa = MixtureOfAgents(
        input_dim=config.model.encoder.latent_dim,
        num_experts=config.model.moa.num_experts,
        expert_hidden=config.model.moa.expert_hidden,
        expert_type=config.model.moa.expert_type,
        top_k=config.model.moa.top_k
    )
    
    router = MemoryAugmentedJEPAMoA(
        input_dim=config.model.encoder.latent_dim,
        memory_dim=config.model.router.memory_dim,
        num_experts=config.model.moa.num_experts,
        top_k=config.model.moa.top_k,
        uncertainty_scale=config.model.router.uncertainty_scale
    )
    
    # Load weights
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    moa.load_state_dict(checkpoint['moa_state_dict'])
    router.load_state_dict(checkpoint['router_state_dict'])
    
    system = MemoryAugmentedJEPAMoA(encoder, moa, router)
    system = system.to(device)
    system.eval()
    
    print("System loaded successfully!")
    
    # Load data
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    print("\nLoading test data...")
    processed_data = load_skab_directory(str(data_dir))
    
    all_files = list(processed_data.keys())
    n_files = len(all_files)
    
    # Strict file-level split (same as training)
    train_files = all_files[:int(n_files * 0.6)]
    val_files = all_files[int(n_files * 0.6):int(n_files * 0.8)]
    test_files = all_files[int(n_files * 0.8):]
    
    print(f"\nTest files ({len(test_files)}): {test_files}")
    
    if len(test_files) == 0:
        print("⚠️  No test files found. Using validation set for threshold calibration only.")
        val_files = all_files[int(n_files * 0.5):]
        test_files = all_files[:int(n_files * 0.5)]
    
    # STEP 1: Calibrate threshold on VALIDATION set only
    print("\n" + "="*60)
    print("STEP 1: Calibrating Threshold on Validation Set")
    print("="*60)
    
    val_dataset = SlidingWindowDataset(
        processed_data=processed_data,
        file_list=val_files,
        sequence_length=config.data.sequence_length,
        stride=config.data.stride,
        mode='val'
    )
    
    val_loader = DataLoader(val_dataset, batch_size=config.data.batch_size, shuffle=False)
    
    if len(val_loader) > 0:
        val_scores, val_labels, _ = get_predictions(system, val_loader, device)
        
        # Find optimal threshold maximizing F1
        optimal_threshold = find_optimal_threshold(val_labels, val_scores)
        print(f"\nOptimal threshold (from Val set): {optimal_threshold:.4f}")
    else:
        # Default threshold if no validation data
        optimal_threshold = 0.5
        print(f"⚠️  No validation data. Using default threshold: {optimal_threshold}")
    
    # STEP 2: Evaluate on blind TEST set
    print("\n" + "="*60)
    print("STEP 2: Evaluating on Blind Test Set")
    print("="*60)
    
    file_results = evaluate_file_level(
        system=system,
        processed_data=processed_data,
        test_files=test_files,
        config=config,
        device=device,
        optimal_threshold=optimal_threshold
    )
    
    # Aggregate metrics across all test files
    if file_results:
        avg_f1 = np.mean([r['f1'] for r in file_results.values()])
        avg_auc_roc = np.mean([r['auc_roc'] for r in file_results.values()])
        avg_auc_pr = np.mean([r['auc_pr'] for r in file_results.values()])
        
        print("\n" + "="*60)
        print("AGGREGATE RESULTS (Blind Test Set)")
        print("="*60)
        print(f"Average F1 Score:     {avg_f1:.4f}")
        print(f"Average AUC-ROC:      {avg_auc_roc:.4f}")
        print(f"Average AUC-PR:       {avg_auc_pr:.4f}")
        print(f"Number of Test Files: {len(file_results)}")
        
        # Save results
        results_summary = {
            'optimal_threshold': float(optimal_threshold),
            'aggregate_metrics': {
                'f1': float(avg_f1),
                'auc_roc': float(avg_auc_roc),
                'auc_pr': float(avg_auc_pr)
            },
            'per_file_results': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                                      for kk, vv in v.items()} 
                                 for k, v in file_results.items()}
        }
        
        with open(output_dir / "evaluation_results.json", 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f"\n✓ Results saved to {output_dir}/evaluation_results.json")
        
        # Generate plots if requested
        if args.plot:
            try:
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                
                # Plot 1: F1 distribution
                f1_scores = [r['f1'] for r in file_results.values()]
                axes[0, 0].hist(f1_scores, bins=10, edgecolor='black', alpha=0.7)
                axes[0, 0].set_xlabel('F1 Score')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].set_title('F1 Score Distribution')
                axes[0, 0].axvline(avg_f1, color='red', linestyle='--', label=f'Mean: {avg_f1:.3f}')
                axes[0, 0].legend()
                
                # Plot 2: AUC-ROC vs AUC-PR
                auc_rocs = [r['auc_roc'] for r in file_results.values()]
                auc_prs = [r['auc_pr'] for r in file_results.values()]
                axes[0, 1].scatter(auc_rocs, auc_prs, alpha=0.6)
                axes[0, 1].set_xlabel('AUC-ROC')
                axes[0, 1].set_ylabel('AUC-PR')
                axes[0, 1].set_title('AUC-ROC vs AUC-PR')
                axes[0, 1].plot([0, 1], [0, 1], 'r--', alpha=0.5)
                
                # Plot 3: Anomalies detected per file
                file_names = list(file_results.keys())
                num_anomalies = [r['num_anomalies'] for r in file_results.values()]
                axes[1, 0].bar(range(len(file_names)), num_anomalies)
                axes[1, 0].set_xticks(range(len(file_names)))
                axes[1, 0].set_xticklabels([f[:15] for f in file_names], rotation=45, ha='right')
                axes[1, 0].set_ylabel('Num Anomalies')
                axes[1, 0].set_title('Anomalies per Test File')
                
                # Plot 4: Metrics comparison
                metrics_names = ['F1', 'AUC-ROC', 'AUC-PR']
                metrics_values = [avg_f1, avg_auc_roc, avg_auc_pr]
                colors = ['#2ecc71', '#3498db', '#e74c3c']
                bars = axes[1, 1].bar(metrics_names, metrics_values, color=colors, alpha=0.7)
                axes[1, 1].set_ylim(0, 1.0)
                axes[1, 1].set_ylabel('Score')
                axes[1, 1].set_title('Aggregate Metrics')
                
                for bar, val in zip(bars, metrics_values):
                    axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                                   f'{val:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                plt.savefig(output_dir / "evaluation_plots.png", dpi=150, bbox_inches='tight')
                print(f"✓ Plots saved to {output_dir}/evaluation_plots.png")
                plt.close()
            except Exception as e:
                print(f"⚠️  Could not generate plots: {e}")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
