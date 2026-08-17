#!/usr/bin/env python3
"""
Phase 3: Train Hierarchical Memory Router with Gumbel-Softmax Selection.

Usage:
    python scripts/train_router.py --config configs/default.yaml --checkpoint ./checkpoints/phase1_2_complete.pt
    
This script handles:
1. Loading pre-trained Encoder and MoA Experts (frozen)
2. Training the Hierarchical Memory Router
3. Learning sparse Top-K expert selection with uncertainty awareness
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from data.dataset import SlidingWindowDataset
from data.preprocessing import load_skab_directory
from models.encoder import CHARMJEPAAEncoder
from models.experts import MixtureOfAgents
from models.router import MemoryAugmentedJEPAMoA
from models.full_system import MemoryAugmentedJEPAMoA
from utils.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train Hierarchical Memory Router")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Phase 1&2 checkpoint")
    parser.add_argument("--data_dir", type=str, default="./data_raw", help="Raw data directory")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Checkpoint output directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--epochs", type=int, default=None)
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


def train_router(system: MemoryAugmentedJEPAMoA,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: torch.device,
                 epochs: int,
                 lr: float,
                 output_dir: str):
    """Train the Hierarchical Memory Router while keeping encoder/experts frozen."""
    print("\n" + "="*60)
    print("PHASE 3: Training Hierarchical Memory Router")
    print("="*60)
    
    # Freeze encoder and experts
    system.encoder.eval()
    system.moa.eval()
    
    for param in system.encoder.parameters():
        param.requires_grad = False
    for param in system.moa.parameters():
        param.requires_grad = False
    
    # Only train router
    system.router.train()
    system.router = system.router.to(device)
    
    optimizer = torch.optim.Adam(system.router.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Combined loss: routing entropy + reconstruction accuracy + uncertainty calibration
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        system.router.train()
        train_loss = 0.0
        routing_entropy_loss = 0.0
        reconstruction_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Router]")
        
        for batch in pbar:
            x = batch['data'].to(device)  # (B, T, C)
            labels = batch.get('labels', torch.zeros(x.size(0))).to(device)
            
            # Forward through full system
            # Returns: anomaly_scores, expert_probs, uncertainty, latent
            anomaly_scores, expert_probs, uncertainty, latent = system(x)
            
            # Target: minimize uncertainty for normal, allow higher for anomalies
            # Also encourage sparse routing (low entropy)
            
            # 1. Routing entropy loss (encourage sparse selection)
            eps = 1e-8
            entropy = -torch.sum(expert_probs * torch.log(expert_probs + eps), dim=-1).mean()
            
            # 2. Reconstruction consistency loss
            # The selected experts should reconstruct well
            recon_loss = anomaly_scores.mean()  # Anomaly score based on reconstruction error
            
            # 3. Uncertainty regularization (penalize high uncertainty on normal samples)
            normal_mask = (labels == 0).float()
            if normal_mask.sum() > 0:
                uncertainty_penalty = (uncertainty.squeeze() * normal_mask).mean()
            else:
                uncertainty_penalty = torch.tensor(0.0, device=device)
            
            # Combined loss
            total_loss = 0.5 * entropy + 0.5 * recon_loss + 0.3 * uncertainty_penalty
            
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(system.router.parameters(), 1.0)
            optimizer.step()
            
            train_loss += total_loss.item()
            routing_entropy_loss += entropy.item()
            reconstruction_loss += recon_loss.item()
            
            pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'entropy': f"{entropy.item():.4f}"
            })
        
        train_loss /= len(train_loader)
        routing_entropy_loss /= len(train_loader)
        reconstruction_loss /= len(train_loader)
        
        # Validation
        system.router.eval()
        val_loss = 0.0
        val_entropy = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                x = batch['data'].to(device)
                labels = batch.get('labels', torch.zeros(x.size(0))).to(device)
                
                anomaly_scores, expert_probs, uncertainty, _ = system(x)
                
                eps = 1e-8
                entropy = -torch.sum(expert_probs * torch.log(expert_probs + eps), dim=-1).mean()
                recon_loss = anomaly_scores.mean()
                
                normal_mask = (labels == 0).float()
                if normal_mask.sum() > 0:
                    uncertainty_penalty = (uncertainty.squeeze() * normal_mask).mean()
                else:
                    uncertainty_penalty = torch.tensor(0.0, device=device)
                
                loss = 0.5 * entropy + 0.5 * recon_loss + 0.3 * uncertainty_penalty
                val_loss += loss.item()
                val_entropy += entropy.item()
        
        val_loss /= len(val_loader)
        val_entropy /= len(val_loader)
        scheduler.step()
        
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Entropy={val_entropy:.4f}")
        
        # Checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = Path(output_dir) / "router_best.pt"
            torch.save({
                'epoch': epoch,
                'router_state_dict': system.router.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_entropy': val_entropy
            }, checkpoint_path)
            print(f"  ✓ Saved best router checkpoint")
    
    # Load best weights
    best_checkpoint = Path(output_dir) / "router_best.pt"
    if best_checkpoint.exists():
        checkpoint = torch.load(best_checkpoint, map_location=device)
        system.router.load_state_dict(checkpoint['router_state_dict'])
        print(f"Loaded best router from epoch {checkpoint['epoch']}")
    
    return system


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
    
    # Load Phase 1&2 checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"\nLoading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Reconstruct models from checkpoint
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
    
    # Create full system
    system = MemoryAugmentedJEPAMoA(encoder, moa, router)
    system = system.to(device)
    
    print("Models loaded successfully!")
    
    # Load data
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    print("\nLoading data...")
    processed_data = load_skab_directory(str(data_dir))
    
    all_files = list(processed_data.keys())
    n_files = len(all_files)
    
    # Use train+val for router training (test remains blind)
    train_files = all_files[:int(n_files * 0.6)]
    val_files = all_files[int(n_files * 0.6):int(n_files * 0.8)]
    
    train_dataset = SlidingWindowDataset(
        processed_data=processed_data,
        file_list=train_files,
        sequence_length=config.data.sequence_length,
        stride=config.data.stride,
        mode='train'
    )
    
    val_dataset = SlidingWindowDataset(
        processed_data=processed_data,
        file_list=val_files,
        sequence_length=config.data.sequence_length,
        stride=config.data.stride,
        mode='val'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Train router
    epochs = args.epochs or config.training.max_epochs_router
    
    trained_system = train_router(
        system=system,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=config.training.learning_rate,
        output_dir=str(output_dir)
    )
    
    # Save complete system
    final_checkpoint = {
        'encoder_state_dict': trained_system.encoder.state_dict(),
        'moa_state_dict': trained_system.moa.state_dict(),
        'router_state_dict': trained_system.router.state_dict(),
        'config': config_dict,
        'input_dim': input_dim
    }
    
    torch.save(final_checkpoint, output_dir / "phase3_complete.pt")
    print(f"\n✓ Phase 3 complete! Full system saved to {output_dir}/phase3_complete.pt")
    
    print("\nNext step: Run 'python scripts/evaluate.py --checkpoint ./checkpoints/phase3_complete.pt' for evaluation")


if __name__ == "__main__":
    main()
