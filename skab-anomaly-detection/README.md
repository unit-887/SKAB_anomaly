# HMA-JEPA-MoS: Hierarchical Memory-Augmented JEPA Mixture-of-Specialists

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

A production-grade, reproducible anomaly detection system for early industrial fault detection on the SKAB benchmark. This implementation accompanies our IEEE paper submission.

## Overview

**HMA-JEPA-MoS** combines:
- **JEPA** (Joint-Embedding Predictive Architecture) for self-supervised representation learning
- **Mixture-of-Specialists** with 6 probabilistic CNN-LSTM experts
- **Hierarchical Memory Router** with Gumbel-Softmax routing
- **Calibrated 6-term Anomaly Scoring** with EWMA dynamic thresholding

### Key Features

✅ Per-file MAD normalization (anti-leakage)  
✅ File-level train/val/test splits  
✅ 4-phase sequential training (no end-to-end)  
✅ Hard Example Mining with warmup  
✅ Evidential uncertainty quantification  
✅ Zero-day anomaly detection capability  
✅ SHAP/Integrated Gradients explanations  
✅ FastAPI microservice deployment  
✅ Docker containerization  

## Quick Start

### Prerequisites

```bash
python >= 3.10
pip >= 21.0
docker (optional, for deployment)
```

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/skab-anomaly-detection.git
cd skab-anomaly-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download SKAB Dataset

```bash
python scripts/download_skab.py --output data/raw
```

This downloads SKAB v0.9 and organizes it into:
```
data/
├── raw/
│   ├── anomaly-free/
│   ├── valve1/
│   ├── valve2/
│   └── other/
├── processed/
└── manifests/
```

### Run Full Pipeline

```bash
# Train all 4 phases sequentially
python scripts/run_pipeline.py \
    --config configs/training.yaml \
    --output outputs/experiment_001

# Evaluate on test set
python scripts/evaluate.py \
    --checkpoint outputs/experiment_001/best_model.pt \
    --output outputs/experiment_001/results.json

# Start inference service
docker-compose up
# or directly:
python scripts/serve.py --checkpoint outputs/experiment_001/best_model.pt
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Raw Input X (B×64×8)                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              CHARM-JEPA Encoder (CNN + Attention)            │
│         Output: Z ∈ R^{B×16×64} (latent sequence)           │
└─────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              │                               │
              ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────────┐
│   Context Z_c (B×12×64) │     │   Target Z_t (B×4×64)       │
│   (for experts)         │     │   (for JEPA loss)           │
└─────────────────────────┘     └─────────────────────────────┘
              │                               ▲
              ▼                               │
┌─────────────────────────────────────────────────────────────┐
│        6 Probabilistic Experts (CNN-LSTM)                    │
│   Each outputs: μ_k, log σ²_k ∈ R^{B×4×64}                  │
│   0: Normal  1: Valve1  2: Valve2  3: Cavitation            │
│   4: Vibration  5: Unknown/Rejection                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│         Hierarchical Memory Router (Bi-GRU)                  │
│   → Macro class prediction (4 classes)                       │
│   → Expert selection (Gumbel-Softmax)                        │
│   → Evidential uncertainty                                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│          Calibrated Anomaly Scorer (6 terms)                 │
│   A_t = β₁ℓ₀ + β₂R + β₃π_fault + β₄u + β₅D + β₆Δ_t         │
│   + EWMA dynamic thresholding with hysteresis               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    Anomaly Alarm (0/1)
```

## Training Phases

| Phase | Component | Loss | Optimizer | LR |
|-------|-----------|------|-----------|-----|
| 1 | JEPA Encoder | L_pred + L_var + L_cov | AdamW | 3e-4 |
| 2 | Specialists | Gaussian NLL + HEM | AdamW | 1e-3 |
| 3 | Router | CE + Focal + Load Balance | AdamW | 5e-4 |
| 4 | Calibration | Grid search β weights | - | - |

## Evaluation Metrics

The system reports comprehensive metrics:

**Primary:**
- Point-wise F1, Precision, Recall
- AUROC, AUPRC
- FAR (False Alarm Rate), MAR (Missed Alarm Rate)
- Range-based F1 (event-level)
- Detection delay (mean, median, p90, p95)
- NAB Score (standard, LowFP, LowFN)

**Secondary:**
- Point-Adjust F1
- Balanced Accuracy
- False alarms per hour
- Bootstrap confidence intervals (1000 iterations)

## Project Structure

```
skab-anomaly-detection/
├── configs/           # YAML configuration files
├── data/              # Data directories
├── src/
│   ├── data/          # Data loading & preprocessing
│   ├── models/        # Neural network architectures
│   ├── training/      # Training scripts & losses
│   ├── evaluation/    # Metrics & reporting
│   ├── explanation/   # SHAP, Integrated Gradients
│   ├── serving/       # FastAPI service
│   └── utils/         # Utilities
├── scripts/           # Entry point scripts
├── tests/             # pytest test suite
├── docker/            # Docker configuration
├── docs/              # Documentation
└── notebooks/         # Paper figures generation
```

## Reproducibility

All experiments are fully reproducible:

```bash
# Set seed for all random operations
export PYTHONHASHSEED=42

# Run with explicit seed
python scripts/run_pipeline.py --seed 42
```

## Docker Deployment

```bash
# Build image
docker build -t skab-anomaly-detection:latest .

# Run service
docker run -p 8000:8000 skab-anomaly-detection:latest

# Or use docker-compose
docker-compose up
```

API endpoints:
- `GET /health` - Health check
- `POST /predict` - Anomaly prediction

## Citation

```bibtex
@article{your-paper-2024,
  title={HMA-JEPA-MoS: Hierarchical Memory-Augmented JEPA Mixture-of-Specialists 
         with Calibrated Hard Example Routing for Early Industrial Anomaly Detection},
  author={Your Name et al.},
  journal={IEEE Transactions on Industrial Informatics},
  year={2024}
}
```

## License

MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- SKAB dataset: [Skoltech Anomaly Benchmark](https://github.com/waico/SKAB)
- JEPA architecture inspired by Yann LeCun's work
- VICReg: [VICReg Paper](https://arxiv.org/abs/2105.04906)
- Barlow Twins: [Barlow Twins Paper](https://arxiv.org/abs/2103.03230)
