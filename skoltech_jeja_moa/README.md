# Memory-Augmented JEPA-MoA for SKAB Anomaly Detection

A state-of-the-art time-series anomaly detection system implementing a **Memory-Augmented JEPA-MoA (Mixture of Agents) with Hard Example Mining** for the Skoltech Anomaly Benchmark (SKAB) dataset.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Multi-Channel Sensor Data                     │
│                      (B, T, C) - Raw SKAB                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              Per-File MAD Normalization                          │
│   median & MAD computed on first 50% of EACH file only          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│           CHARM-JEPA Encoder (Shared Foundation)                 │
│  • Channel-Aware Position Embeddings                             │
│  • Block Masking for JEPA-style learning                         │
│  • EMA Target Network (prevents collapse)                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                    Latent Space (B, seq, D)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────────────┐
│   Mixture of Agents     │     │  Hierarchical Memory Router     │
│  • 4 Specialist LSTMs   │◄────│  • GRU Memory Layer             │
│  • Trained per fault    │     │  • Gumbel-Softmax Top-K         │
│    type cluster         │     │  • Uncertainty Injection        │
└─────────────────────────┘     └─────────────────────────────────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              Anomaly Score + Epistemic Uncertainty               │
│         Final Prediction: anomaly = f(reconstruction, unc)       │
└─────────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
skoltech_jeja_moa/
├── data/
│   ├── __init__.py
│   ├── preprocessing.py      # Per-File MAD Normalization
│   ├── dataset.py            # SlidingWindowDataset (File Boundary Isolation)
│   └── datamodule.py         # PyTorch Lightning DataModule
│
├── models/
│   ├── __init__.py
│   ├── encoder.py            # CHARM-JEPA Encoder
│   ├── experts.py            # MoA Specialist Heads
│   ├── hem_loss.py           # Hard Example Mining Loss
│   ├── router.py             # Hierarchical Memory Router
│   └── full_system.py        # Complete System Integration
│
├── utils/
│   ├── __init__.py
│   ├── metrics.py            # F1, AUC-ROC, AUC-PR, NAB Scoring
│   └── config.py             # Configuration Management
│
├── scripts/
│   ├── train_experts.py      # Phase 1&2: Train Encoder + Experts
│   ├── train_router.py       # Phase 3: Train Router
│   └── evaluate.py           # Phase 4: Blind Test Evaluation
│
├── configs/
│   └── default.yaml          # Hyperparameters
│
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Step 1: Environment Setup

```bash
# Clone or navigate to project
cd skoltech_jeja_moa

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download SKAB Dataset

Download from: https://github.com/aimclub/skab
```bash
# Place CSV files in data_raw directory
mkdir -p data_raw
# Copy all .csv files from SKAB to ./data_raw/
```

### Step 3: Training Pipeline

#### Phase 1 & 2: Train Encoder and MoA Experts
```bash
python scripts/train_experts.py \
    --config configs/default.yaml \
    --data_dir ./data_raw \
    --output_dir ./checkpoints \
    --device auto
```

This will:
- Preprocess data with per-file MAD normalization
- Train CHARM-JEPA encoder (50 epochs)
- Train 4 specialist LSTM heads with Hard Example Mining (30 epochs)
- Save checkpoint: `./checkpoints/phase1_2_complete.pt`

#### Phase 3: Train Hierarchical Memory Router
```bash
python scripts/train_router.py \
    --config configs/default.yaml \
    --checkpoint ./checkpoints/phase1_2_complete.pt \
    --data_dir ./data_raw \
    --output_dir ./checkpoints \
    --device auto
```

This will:
- Load pre-trained encoder and experts (frozen)
- Train router with Gumbel-Softmax selection (20 epochs)
- Save complete system: `./checkpoints/phase3_complete.pt`

### Step 4: Evaluation on Blind Test Set

```bash
python scripts/evaluate.py \
    --checkpoint ./checkpoints/phase3_complete.pt \
    --data_dir ./data_raw \
    --output_dir ./results \
    --device auto \
    --plot
```

Outputs:
- `evaluation_results.json` - All metrics
- `evaluation_plots.png` - Visualization (if `--plot` flag used)

## 📊 Evaluation Metrics

The system is evaluated strictly on the **blind test set** using:

| Metric | Description | SKAB Priority |
|--------|-------------|---------------|
| **F1 Score** | Harmonic mean of Precision & Recall | ⭐ Primary |
| **AUC-ROC** | Area Under ROC Curve | Secondary |
| **AUC-PR** | Area Under Precision-Recall Curve | Secondary |
| **NAB Score** | Numenta Anomaly Benchmark (window-based) | Optional |

**Important:** Thresholds are calibrated ONLY on the validation set, never on the test set.

## 🔬 Key Features

### 1. Zero-Leakage Data Pipeline
- ✅ **File Boundary Isolation**: Sliding windows never cross file boundaries
- ✅ **Per-File MAD Normalization**: Statistics computed on first 50% of each file only
- ✅ **File-Level Splits**: Train/Val/Test split at file level, not sample level

### 2. CHARM-JEPA Encoder
- Channel-Aware Representation Modeling
- EMA Target Network with decay τ = 0.99
- Block masking (40% ratio) to prevent representation collapse

### 3. Mixture of Agents (MoA)
- 4 lightweight LSTM specialists
- Each expert trained on specific fault clusters
- Hard Example Mining: backpropagate only on top 10% hardest samples

### 4. Hierarchical Memory Router
- GRU memory layer tracking temporal state
- Gumbel-Softmax for differentiable Top-K selection
- Epistemic uncertainty injection for zero-day fault detection

## ⚙️ Configuration

Edit `configs/default.yaml` to adjust:

```yaml
data:
  sequence_length: 100      # Time steps per window
  stride: 10                # Sliding window stride
  batch_size: 64

model:
  encoder:
    latent_dim: 256
    ema_decay: 0.99
    mask_ratio: 0.4
  
  moa:
    num_experts: 4
    top_k: 2                # Select top 2 experts per sample
  
  hem:
    percentile: 90          # Top 10% hardest examples
```

## 🖥️ Hardware Requirements

- **Minimum**: CPU (slow training)
- **Recommended**: NVIDIA GPU with 8GB+ VRAM
- **Optimal**: NVIDIA GPU with 16GB+ VRAM (RTX 3080/4080 or better)

The code automatically detects and uses:
- CUDA (NVIDIA GPUs)
- MPS (Apple Silicon Macs)
- CPU (fallback)

## 📝 Mathematical Formulation

### Per-File MAD Normalization
$$\text{median}_c = \text{median}(X_{[:T/2, c]})$$
$$\text{MAD}_c = \text{median}(|X_{[:T/2, c]} - \text{median}_c|)$$
$$x_{\text{norm}}[t, c] = \frac{x[t, c] - \text{median}_c}{\text{MAD}_c + \epsilon}$$

### EMA Target Update
$$\theta_{\text{target}} \leftarrow \tau \theta_{\text{target}} + (1 - \tau) \theta_{\text{online}}$$

### Hard Example Mining
$$\mathcal{L}_{\text{HEM}} = \frac{1}{|H|} \sum_{i \in H} \ell(f(x_i), y_i)$$
where $H = \{i : \text{error}_i \geq \text{percentile}_{p}(\text{errors})\}$

### Gumbel-Softmax Routing
$$g_i = -\log(-\log(U_i)), \quad U_i \sim \text{Uniform}(0,1)$$
$$\pi_i = \text{softmax}\left(\frac{\log(\alpha_i) + g_i}{\tau_{\text{gumbel}}}\right)$$

## 🐛 Troubleshooting

### "No data loaded" error
Ensure your `data_raw/` directory contains `.csv` files from SKAB.

### CUDA out of memory
Reduce `batch_size` in `configs/default.yaml` to 32 or 16.

### Slow training on CPU
Training on CPU will be slow. Consider using Google Colab (free GPU) or reducing epochs for testing.

## 📄 License

MIT License - See LICENSE file for details.

## 🙏 Acknowledgments

- SKAB Dataset: https://github.com/aimclub/skab
- JEPA Architecture: Yann LeCun et al.
- Mixture of Experts: Shazeer et al.
