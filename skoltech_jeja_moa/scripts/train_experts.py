#!/usr/bin/env python3
"""
Phase 1 & 2: Train CHARM-JEPA Encoder and MoA Specialists with Hard Example Mining.

Usage:
    python scripts/train_experts.py --config configs/default.yaml
    
This script handles:
1. Data loading with per-file MAD normalization
2. Training the JEPA encoder (unsupervised reconstruction)
3. Training specialist heads with Hard Example Mining
"""

import os
import sys
import argparse
import json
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
from data.preprocessing import PerFileMADNormalizer as PerFileNormalizer, process_skab_directory as load_skab_directory
from models.encoder import CHARMJEPAAEncoder
from models.experts import MixtureOfAgents, SpecialistLSTMHead
from models.hem_loss import HardExampleMiningLoss
from utils.metrics import compute_per_series_f1 as compute_metrics
from utils.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Train JEPA Encoder and MoA Experts")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--data_dir", type=str, default="./data_raw", help="Raw data directory")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Checkpoint output directory")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu", "mps"])
    parser.add_argument("--epochs_encoder", type=int, default=None)
    parser.add_argument("--epochs_experts", type=int, default=None)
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


def train_encoder(model: CHARMJEPAAEncoder, 
                  train_loader: DataLoader, 
                  val_loader: DataLoader,
                  device: torch.device,
                  epochs: int,
                  lr: float,
                  output_dir: str):
    """Train the CHARM-JEPA encoder with masked reconstruction loss."""
    print("\n" + "="*60)
    print("PHASE 1: Training CHARM-JEPA Encoder")
    print("="*60)
    
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 10
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for batch in pbar:
            x = batch['data'].to(device)  # (B, T, C)
            mask = batch.get('mask')
            if mask is not None:
                mask = mask.to(device)
            
            # Forward pass with masking
            loss = model(x, mask=mask)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # Update EMA target
            model.update_ema_target()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch['data'].to(device)
                mask = batch.get('mask')
                if mask is not None:
                    mask = mask.to(device)
                loss = model(x, mask=mask)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        scheduler.step()
        
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        
        # Early stopping and checkpointing
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint_path = Path(output_dir) / "encoder_best.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss
            }, checkpoint_path)
            print(f"  ✓ Saved best encoder checkpoint (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best weights
    best_checkpoint = Path(output_dir) / "encoder_best.pt"
    if best_checkpoint.exists():
        checkpoint = torch.load(best_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best encoder from epoch {checkpoint['epoch']}")
    
    return model


def train_experts(moa: MixtureOfAgents,
                  encoder: CHARMJEPAAEncoder,
                  train_loader: DataLoader,
                  val_loader: DataLoader,
                  device: torch.device,
                  epochs: int,
                  lr: float,
                  hem_percentile: int,
                  output_dir: str):
    """Train MoA specialists with Hard Example Mining."""
    print("\n" + "="*60)
    print("PHASE 2: Training MoA Specialists with Hard Example Mining")
    print("="*60)
    
    # Freeze encoder
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    
    moa = moa.to(device)
    encoder = encoder.to(device)
    
    # Separate optimizers for each expert
    expert_optimizers = []
    for expert in moa.experts:
        opt = torch.optim.Adam(expert.parameters(), lr=lr, weight_decay=1e-5)
        expert_optimizers.append(opt)
    
    hem_criterion = HardExampleMiningLoss(percentile=hem_percentile)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        moa.train()
        train_loss = 0.0
        total_hard_samples = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Experts]")
        
        for batch_idx, batch in enumerate(pbar):
            x = batch['data'].to(device)  # (B, T, C)
            labels = batch.get('labels', torch.zeros(x.size(0))).to(device)
            
            # Get latent representations from frozen encoder
            with torch.no_grad():
                latent = encoder.encode(x)  # (B, T/patch, D)
                if len(latent.shape) == 2:
                    latent = latent.unsqueeze(1)  # Ensure (B, seq, D)
            
            # Route to experts and get predictions
            expert_outputs, routing_probs = moa(latent)
            
            # Compute HEM loss for each expert
            total_expert_loss = 0.0
            hard_count = 0
            
            for expert_idx, (expert_out, expert) in enumerate(zip(expert_outputs, moa.experts)):
                # Reconstruction or classification loss depending on setup
                # Here we use MSE for reconstruction of latent dynamics
                target = latent  # Predict next latent or reconstruct current
                
                # Hard Example Mining: only backprop on top p% errors
                loss = hem_criterion(expert_out, target, labels)
                
                expert_optimizers[expert_idx].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0)
                expert_optimizers[expert_idx].step()
                
                total_expert_loss += loss.item()
                hard_count += 1
            
            avg_expert_loss = total_expert_loss / len(moa.experts)
            train_loss += avg_expert_loss
            
            pbar.set_postfix({'expert_loss': f"{avg_expert_loss:.4f}"})
        
        train_loss /= len(train_loader)
        
        # Validation
        moa.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch['data'].to(device)
                with torch.no_grad():
                    latent = encoder.encode(x)
                    if len(latent.shape) == 2:
                        latent = latent.unsqueeze(1)
                
                expert_outputs, _ = moa(latent)
                
                # Simple validation loss (average across experts)
                for expert_out in expert_outputs:
                    loss = nn.MSELoss()(expert_out, latent)
                    val_loss += loss.item()
        
        val_loss /= (len(val_loader) * len(moa.experts))
        
        print(f"Epoch {epoch+1}: Expert Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = Path(output_dir) / "moa_experts_best.pt"
            torch.save({
                'epoch': epoch,
                'moa_state_dict': moa.state_dict(),
                'val_loss': val_loss
            }, checkpoint_path)
            print(f"  ✓ Saved best MoA checkpoint")
    
    # Load best weights
    best_checkpoint = Path(output_dir) / "moa_experts_best.pt"
    if best_checkpoint.exists():
        checkpoint = torch.load(best_checkpoint, map_location=device)
        moa.load_state_dict(checkpoint['moa_state_dict'])
        print(f"Loaded best MoA from epoch {checkpoint['epoch']}")
    
    return moa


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
    
    # Check if data exists
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"\n⚠️  WARNING: Data directory '{data_dir}' does not exist.")
        print("Creating dummy data for testing...")
        
        # Create dummy data
        from data.preprocessing import PerFileMADNormalizer as PerFileNormalizer
        import pandas as pd
        
        data_dir.mkdir(parents=True, exist_ok=True)
        normalizer = PerFileNormalizer()
        
        # Generate 3 dummy files
        for i in range(3):
            t = np.linspace(0, 100, 1000)
            dummy_data = {
                'timestamp': t,
                'sensor_1': np.sin(t + i) + np.random.normal(0, 0.1, 1000),
                'sensor_2': np.cos(t + i) + np.random.normal(0, 0.1, 1000),
                'sensor_3': np.sin(2*t) + np.random.normal(0, 0.1, 1000),
                'label': np.zeros(1000)
            }
            # Add anomaly in second half for file 2 and 3
            if i > 0:
                dummy_data['sensor_1'][800:] += 5.0
                dummy_data['label'][800:] = 1
            
            df = pd.DataFrame(dummy_data)
            df.to_csv(data_dir / f"dummy_file_{i}.csv", index=False)
        
        print(f"Created 3 dummy files in {data_dir}")
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    processed_data = load_skab_directory(str(data_dir))
    
    if not processed_data:
        raise ValueError("No data loaded. Check your data directory.")
    
    # Determine input dimensions from data
    first_key = list(processed_data.keys())[0]
    first_data, first_meta = processed_data[first_key]
    input_dim = first_meta['num_channels']
    
    print(f"Detected {input_dim} sensor channels")
    
    # Update config with actual input dim
    config.model.encoder.input_dim = input_dim
    
    # Create datasets
    all_files = list(processed_data.keys())
    n_files = len(all_files)
    
    train_files = all_files[:int(n_files * 0.6)]
    val_files = all_files[int(n_files * 0.6):int(n_files * 0.8)]
    test_files = all_files[int(n_files * 0.8):]
    
    print(f"\nFile splits - Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    
    # Create datasets with file-level isolation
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
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.data.batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Initialize models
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
    
    # Training phases
    epochs_encoder = args.epochs_encoder or config.training.max_epochs_encoder
    epochs_experts = args.epochs_experts or config.training.max_epochs_experts
    
    # Phase 1: Train Encoder
    trained_encoder = train_encoder(
        model=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs_encoder,
        lr=config.training.learning_rate,
        output_dir=str(output_dir)
    )
    
    # Phase 2: Train Experts with HEM
    trained_moa = train_experts(
        moa=moa,
        encoder=trained_encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs_experts,
        lr=config.training.learning_rate,
        hem_percentile=config.model.hem.percentile,
        output_dir=str(output_dir)
    )
    
    # Save final combined checkpoint
    final_checkpoint = {
        'encoder_state_dict': trained_encoder.state_dict(),
        'moa_state_dict': trained_moa.state_dict(),
        'config': config_dict,
        'input_dim': input_dim
    }
    
    torch.save(final_checkpoint, output_dir / "phase1_2_complete.pt")
    print(f"\n✓ Phase 1 & 2 complete! Checkpoint saved to {output_dir}/phase1_2_complete.pt")
    
    print("\nNext step: Run 'python scripts/train_router.py' to train the Hierarchical Memory Router")


if __name__ == "__main__":
    main()
