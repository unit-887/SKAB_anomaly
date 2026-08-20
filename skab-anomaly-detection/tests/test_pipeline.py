"""
End-to-end pipeline test.

Tests the complete training and evaluation pipeline with synthetic data.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.loader import load_skab_dataset
from data.normalizer import PerFileMADNormalizer
from data.splitter import file_level_split
from data.windowing import generate_sliding_windows
from models.encoder import CharmJepaEncoder
from models.jepa import JepaPredictor, EmaTargetEncoder
from models.experts import MixtureOfSpecialists
from models.router import HierarchicalMemoryRouter
from models.anomaly_score import CalibratedAnomalyScorer
from training.losses import JepaLoss, gaussian_nll_loss, FocalLoss


class TestPipelineIntegration:
    """Test end-to-end pipeline integration."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test artifacts."""
        tmpdir = tempfile.mkdtemp()
        yield Path(tmpdir)
        shutil.rmtree(tmpdir)

    def test_data_pipeline_integration(self, temp_dir):
        """Test data loading → normalization → splitting → windowing."""
        # Create minimal synthetic SKAB-like data
        import pandas as pd

        data_dir = temp_dir / "skab_test"
        data_dir.mkdir()

        # Create anomaly-free file
        df_normal = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=100, freq="s"),
            "Accelerometer1RMS": np.random.randn(100),
            "Accelerometer2RMS": np.random.randn(100),
            "Current": np.random.randn(100),
            "Pressure": np.random.randn(100),
            "Temperature": np.random.randn(100),
            "Thermocouple": np.random.randn(100),
            "Voltage": np.random.randn(100),
            "VolumeFlowRateRMS": np.random.randn(100),
        })
        (data_dir / "anomaly_free_1.csv").write_text(df_normal.to_csv(index=False))

        # Create valve1 file with anomaly
        df_valve1 = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=100, freq="s"),
            "Accelerometer1RMS": np.random.randn(100),
            "Accelerometer2RMS": np.random.randn(100),
            "Current": np.random.randn(100),
            "Pressure": np.random.randn(100),
            "Temperature": np.random.randn(100),
            "Thermocouple": np.random.randn(100),
            "Voltage": np.random.randn(100),
            "VolumeFlowRateRMS": np.random.randn(100),
            "anomaly": [0] * 50 + [1] * 50,
            "changepoint": [0] * 49 + [1] + [0] * 49,
        })
        (data_dir / "valve1_1.csv").write_text(df_valve1.to_csv(index=False))

        # Load dataset
        files_dict, file_ids = load_skab_dataset(data_dir)

        assert len(files_dict) == 2
        assert "anomaly_free_1" in file_ids
        assert "valve1_1" in file_ids

        # Normalize
        normalizer = PerFileMADNormalizer(normal_fraction=0.5)
        normalized_files = {}
        for file_id, df in files_dict.items():
            normalized_files[file_id] = normalizer.fit_transform(df, file_id)

        # Split
        train_files, val_files, test_files = file_level_split(
            file_ids, train_ratio=0.6, val_ratio=0.2, seed=42
        )

        assert len(train_files) > 0
        assert "anomaly_free_1" in train_files  # Should be in training

        # Window
        windows = []
        for file_id in train_files[:1]:  # Just test one file
            df = normalized_files[file_id]
            file_windows = generate_sliding_windows(
                df, window_size=16, stride=1, file_id=file_id
            )
            windows.extend(file_windows)

        assert len(windows) > 0
        assert all("features" in w for w in windows)
        assert all("label_point" in w for w in windows)

    def test_model_forward_integration(self):
        """Test all model components work together."""
        batch_size = 4

        # Encoder
        encoder = CharmJepaEncoder(
            input_channels=8,
            hidden_dim=64,
            latent_dim=64,
            num_layers=4,
            latent_seq_len=16,
        )

        # JEPA Predictor
        predictor = JepaPredictor(
            context_len=12,
            target_len=4,
            latent_dim=64,
            hidden_dim=128,
        )

        # EMA Target
        target_encoder = EmaTargetEncoder(
            encoder_module=predictor,
            ema_decay=0.999,
        )

        # Experts
        mos = MixtureOfSpecialists(
            num_experts=6,
            latent_dim=64,
            context_len=12,
            target_len=4,
            hidden_dim=128,
            lstm_hidden=128,
            num_layers=2,
            dropout=0.2,
        )

        # Router
        router = HierarchicalMemoryRouter(
            latent_dim=64,
            latent_seq_len=16,
            hidden_dim=128,
            num_macro_classes=4,
            num_experts=6,
        )

        # Anomaly Scorer
        scorer = CalibratedAnomalyScorer(
            num_experts=6,
            ewma_alpha=0.3,
            ewma_z=3.0,
            hysteresis_raise=3,
            hysteresis_clear=5,
        )

        # Forward pass through entire pipeline
        x = torch.randn(batch_size, 64, 8)

        # Encode
        z = encoder(x)
        assert z.shape == (batch_size, 16, 64)

        # Split context and target
        z_c = z[:, :12, :]
        z_t = z[:, 12:, :]

        # JEPA prediction
        z_pred = predictor(z_c)
        assert z_pred.shape == (batch_size, 4, 64)

        # Target encoding (no gradients)
        z_target = target_encoder.encode(z_c)
        assert not z_target.requires_grad

        # Expert NLL computation
        mu, logvar, expert_probs = mos(z_c)
        expert_nll = gaussian_nll_loss(mu, logvar, z_t.unsqueeze(1).expand(-1, 6, -1, -1))
        assert expert_nll.shape == (batch_size, 6)

        # Router
        macro_logits, expert_logits, uncertainty = router(z)
        router_probs = torch.softmax(expert_logits, dim=1)

        # Anomaly score
        mahalanobis_dist = torch.rand(batch_size, 1) * 10
        transition_surprise = torch.rand(batch_size, 1)

        score = scorer.compute_score(
            expert_nll=expert_nll,
            router_probs=router_probs,
            uncertainty=uncertainty,
            mahalanobis_dist=mahalanobis_dist,
            transition_surprise=transition_surprise,
        )

        assert score.shape == (batch_size,)
        assert not torch.isnan(score).any()

    def test_loss_functions_integration(self):
        """Test all loss functions work together."""
        batch_size = 4

        # JEPA Loss
        jepa_loss_fn = JepaLoss(lambda_v=1.0, lambda_c=0.01)
        z_pred = torch.randn(batch_size, 4, 64)
        z_target = torch.randn(batch_size, 4, 64)
        jepa_loss, jepa_components = jepa_loss_fn(z_pred, z_target)
        assert jepa_loss.ndim == 0

        # Gaussian NLL
        mu = torch.randn(batch_size, 4, 64)
        logvar = torch.clamp(torch.randn(batch_size, 4, 64), -5, 5)
        target = torch.randn(batch_size, 4, 64)
        nll = gaussian_nll_loss(mu, logvar, target)
        assert nll.ndim == 0

        # Focal Loss
        focal_loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
        logits = torch.randn(batch_size, 6)
        labels = torch.randint(0, 6, (batch_size,))
        focal_loss = focal_loss_fn(logits, labels)
        assert focal_loss.ndim == 0

    def test_gradient_flow_full_pipeline(self):
        """Test gradients flow through entire trainable pipeline."""
        batch_size = 4
        x = torch.randn(batch_size, 64, 8, requires_grad=True)

        encoder = CharmJepaEncoder(
            input_channels=8,
            hidden_dim=64,
            latent_dim=64,
            num_layers=4,
            latent_seq_len=16,
        )

        predictor = JepaPredictor(
            context_len=12,
            target_len=4,
            latent_dim=64,
            hidden_dim=128,
        )

        # Forward
        z = encoder(x)
        z_c = z[:, :12, :]
        z_pred = predictor(z_c)

        # Loss
        z_target = torch.randn_like(z_c[:, 12:, :])
        loss_fn = JepaLoss(lambda_v=0.1, lambda_c=0.01)
        loss, _ = loss_fn(z_pred, z_target)

        # Backward
        loss.backward()

        # Check gradients exist
        assert x.grad is not None
        for name, param in encoder.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
        for name, param in predictor.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
