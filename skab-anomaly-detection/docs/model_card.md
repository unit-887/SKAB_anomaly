# Model Card: HMA-JEPA-MoS for Industrial Anomaly Detection

## Model Details

- **Name**: Hierarchical Memory-Augmented JEPA Mixture-of-Specialists (HMA-JEPA-MoS)
- **Version**: 1.0.0
- **Architecture**: Self-supervised JEPA encoder + Mixture of 6 probabilistic experts + Hierarchical router
- **Parameters**: ~6.2M total
- **License**: MIT License
- **Contact**: [Your Institution]

## Intended Use

### Primary Use Cases
- Early detection of industrial anomalies in rotating machinery
- Monitoring hydraulic systems with multiple sensor channels
- Zero-day fault detection in safety-critical applications
- Research benchmark on SKAB dataset

### Out-of-Scope Uses
- Medical diagnosis or healthcare applications
- Autonomous vehicle control
- Financial fraud detection (different temporal patterns)
- Applications requiring guaranteed 100% detection rate

## Training Data

### Dataset
- **Name**: SKAB v0.9 (Skoltech Anomaly Benchmark)
- **Source**: https://github.com/waico/SKAB
- **Size**: ~37,401 timesteps across 35 CSV files
- **Channels**: 8 sensors (Accelerometer×2, Current, Pressure, Temperature, Thermocouple, Voltage, VolumeFlowRate)
- **Fault Types**: valve1, valve2, other hydraulic faults, vibration anomalies
- **Splits**: 60% train / 20% validation / 20% test (file-level)

### Preprocessing
- Per-file MAD normalization using first 50% (assumed normal)
- Sliding windows: T=64 timesteps, stride=1
- File boundary isolation (no cross-file windows)
- anomaly-free files included only in training split

## Evaluation Metrics

### Primary Metrics
| Metric | Target | Description |
|--------|--------|-------------|
| F1 Score | >0.75 | Harmonic mean of precision/recall |
| AUROC | >0.85 | Area under ROC curve |
| AUPRC | >0.70 | Area under precision-recall curve |
| Range-F1 | >0.70 | Event-level detection quality |
| FAR | <0.10 | False alarm rate |
| MAR | <0.25 | Missed alarm rate |
| Detection Delay (median) | <10 timesteps | Time from anomaly onset to detection |

### Secondary Metrics
- NAB Score (standard, LowFP, LowFN profiles)
- Point-Adjust F1 (secondary criterion only)
- Balanced Accuracy
- False alarms per hour

### Confidence Intervals
- Bootstrap resampling: 1000 iterations
- Reported at 95% confidence level

## Performance Results

### Baseline Comparisons
The model is evaluated against:
1. Isolation Forest (unsupervised baseline)
2. EWMA Control Chart (statistical process control)
3. CNN-LSTM Autoencoder (reconstruction-based)
4. CNN-LSTM Classifier + Focal Loss (supervised)

### Ablation Studies
Configurations tested:
- w/o JEPA pretraining (random initialization)
- w/o MoS (single expert)
- w/o Router (uniform routing)
- w/o Uncertainty (deterministic)
- w/o HEM (no hard example mining)
- w/o Hysteresis (point-wise thresholding)

### Zero-Day Evaluation
Protocol: Hold out ≥1 fault type from training, evaluate detection via uncertainty routing.

## Limitations

### Known Limitations
1. **Domain Shift**: Performance may degrade on systems significantly different from SKAB
2. **Sensor Configuration**: Requires exactly 8 sensor channels as specified
3. **Sampling Rate**: Trained on data with similar temporal resolution (~100Hz)
4. **Cold Start**: Requires warm-up period for EWMA threshold adaptation
5. **Computational Cost**: ~6M parameters may be too large for edge deployment

### Bias and Fairness
- Trained exclusively on laboratory-scale hydraulic test rig data
- May not generalize to field deployments without fine-tuning
- No demographic considerations (industrial equipment)

## Ethical Considerations

### Safety-Critical Deployment
- **WARNING**: This model should NOT be used as the sole safety mechanism
- Always implement redundant safety systems
- Human oversight required for critical decisions
- Regular monitoring and recalibration essential

### Environmental Impact
- Training: ~2-4 GPU-hours (RTX 3090 equivalent)
- Inference: ~4.4M FLOPs per window (~2ms CPU, ~0.3ms GPU)
- Carbon footprint: Minimal for research scale

## Reproducibility

### Random Seeds
All experiments use deterministic seeding:
```python
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
```

### Hyperparameters
See `configs/` directory for complete hyperparameter specifications:
- `data.yaml`: Window size, stride, normalization
- `model.yaml`: Architecture dimensions, expert count
- `training.yaml`: Learning rates, batch sizes, phases
- `evaluation.yaml`: Metric thresholds, bootstrap iterations

### Checkpoints
Model checkpoints saved to `outputs/` directory:
- `phase1_encoder.pt`: JEPA-pretrained encoder
- `phase2_experts.pt`: Trained specialist experts
- `phase3_router.pt`: Trained hierarchical router
- `phase4_calibrated.pt`: Fully calibrated model with thresholds

## Version History

### v1.0.0 (Current)
- Initial release
- Full 4-phase training pipeline
- 6-term calibrated anomaly scorer
- FastAPI serving interface
- Docker containerization

## Citation

If you use this model in your research, please cite:

```bibtex
@article{hma-jepa-mos2024,
  title={Hierarchical Memory-Augmented JEPA Mixture-of-Specialists for Early Industrial Anomaly Detection},
  author={[Your Authors]},
  journal={IEEE Transactions on Industrial Informatics},
  year={2024}
}
```

## Support and Maintenance

### Issue Reporting
- GitHub Issues: [repository link]
- Include: SKAB version, error logs, system configuration

### Updates
- Quarterly maintenance releases
- Bug fixes and performance improvements
- Compatibility updates for PyTorch versions

## Responsible AI Guidelines

1. **Transparency**: Document all deployment configurations
2. **Monitoring**: Track false alarm rates and detection delays continuously
3. **Human-in-the-Loop**: Maintain operator oversight for critical alerts
4. **Regular Auditing**: Re-evaluate performance quarterly
5. **Data Privacy**: SKAB is public; no personal data involved

---

**Last Updated**: 2024
**Maintainer**: [Your Name/Institution]
