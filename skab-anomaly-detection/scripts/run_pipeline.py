#!/usr/bin/env python3
"""Main pipeline orchestration script.

Runs the complete 4-phase training pipeline for the HMA-JEPA-MoS
anomaly detection system on SKAB dataset.

Usage:
    python scripts/run_pipeline.py --config configs/training.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.loader import SKABDataLoader
from src.data.normalizer import PerFileMADNormalizer
from src.data.splitter import FileLevelSplitter
from src.data.windowing import SlidingWindowGenerator, WindowedDataset
from src.models.encoder import CHARMJEPAEncoder
from src.models.jepa import JEPAPredictor
from src.models.experts import MixtureOfSpecialists
from src.models.router import HierarchicalMemoryRouter
from src.models.anomaly_score import CalibratedAnomalyScorer
from src.training.train_phase1 import run_phase1
from src.training.train_phase2 import run_phase2
from src.utils.seeding import set_all_seeds
from src.utils.logging import setup_logging


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run complete HMA-JEPA-MoS training pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training.yaml",
        help="Path to training configuration YAML",
    )
    parser.add_argument(
        "--data-config",
        type=str,
        default="configs/data.yaml",
        help="Path to data configuration YAML",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model.yaml",
        help="Path to model configuration YAML",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory containing SKAB dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "1-2", "1-3"],
        help="Which phases to run (default: all)",
    )
    parser.add_argument(
        "--skip-preprocessing",
        action="store_true",
        help="Skip data preprocessing if already done",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu, default: auto)",
    )

    return parser.parse_args()


def load_configs(args: argparse.Namespace) -> dict:
    """Load all configuration files."""
    configs = {}

    with open(args.data_config) as f:
        configs["data"] = yaml.safe_load(f)

    with open(args.model_config) as f:
        configs["model"] = yaml.safe_load(f)

    with open(args.config) as f:
        configs["training"] = yaml.safe_load(f)

    return configs


def prepare_data(
    configs: dict,
    data_dir: Path,
    output_dir: Path,
    skip_preprocessing: bool = False,
) -> tuple[WindowedDataset, WindowedDataset, WindowedDataset]:
    """Prepare and preprocess SKAB dataset.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).
    """
    logger.info("=" * 60)
    logger.info("PHASE 0: Data Preparation")
    logger.info("=" * 60)

    processed_dir = output_dir / "processed_data"
    manifests_dir = output_dir / "manifests"

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Check if preprocessing already done
    train_manifest = manifests_dir / "train_manifest.csv"
    val_manifest = manifests_dir / "val_manifest.csv"
    test_manifest = manifests_dir / "test_manifest.csv"

    if skip_preprocessing and train_manifest.exists():
        logger.info("Loading preprocessed data from manifests...")

        train_dataset = WindowedDataset(train_manifest)
        val_dataset = WindowedDataset(val_manifest)
        test_dataset = WindowedDataset(test_manifest)

        logger.info(f"Loaded {len(train_dataset)} train windows")
        logger.info(f"Loaded {len(val_dataset)} val windows")
        logger.info(f"Loaded {len(test_dataset)} test windows")

        return train_dataset, val_dataset, test_dataset

    # Step 1: Load raw data
    logger.info("Loading SKAB dataset...")
    loader = SKABDataLoader(
        data_dir=data_dir,
        alias_mapping=configs["data"].get("alias_mapping", {}),
    )

    raw_data = loader.load_all()
    logger.info(f"Loaded {len(raw_data)} files")

    # Step 2: Validate data
    from src.data.validator import SKABValidator

    validator = SKABValidator()
    valid_data = []
    for file_id, df in raw_data.items():
        if validator.validate(df):
            valid_data.append((file_id, df))
        else:
            logger.warning(f"Skipping invalid file: {file_id}")

    logger.info(f"Validated {len(valid_data)} files")

    # Step 3: Normalize (per-file MAD)
    logger.info("Applying per-file MAD normalization...")
    normalizer = PerFileMADNormalizer(
        normal_fraction=configs["data"].get("normal_fraction", 0.5),
    )

    normalized_data = {}
    for file_id, df in valid_data:
        normalized_data[file_id] = normalizer.normalize(df)

    # Step 4: Split files
    logger.info("Creating file-level splits...")
    splitter = FileLevelSplitter(
        train_ratio=configs["data"].get("train_ratio", 0.6),
        val_ratio=configs["data"].get("val_ratio", 0.2),
        seed=configs["data"].get("seed", 42),
    )

    # Ensure anomaly-free files are in training
    anomaly_free_files = [
        fid for fid in normalized_data.keys() if "anomaly_free" in fid.lower()
    ]

    train_files, val_files, test_files = splitter.split(
        list(normalized_data.keys()),
        ensure_in_train=anomaly_free_files,
    )

    logger.info(f"Train files: {len(train_files)}")
    logger.info(f"Val files: {len(val_files)}")
    logger.info(f"Test files: {len(test_files)}")

    # Save manifests
    train_df = splitter.create_manifest(train_files, normalized_data, manifests_dir / "train_manifest.csv")
    val_df = splitter.create_manifest(val_files, normalized_data, manifests_dir / "val_manifest.csv")
    test_df = splitter.create_manifest(test_files, normalized_data, manifests_dir / "test_manifest.csv")

    # Step 5: Generate sliding windows
    logger.info("Generating sliding windows...")
    window_gen = SlidingWindowGenerator(
        window_size=configs["data"].get("window_size", 64),
        stride=configs["data"].get("stride", 1),
    )

    train_windows = window_gen.generate_from_manifest(train_df)
    val_windows = window_gen.generate_from_manifest(val_df)
    test_windows = window_gen.generate_from_manifest(test_df)

    # Create datasets
    train_dataset = WindowedDataset.from_windows(train_windows)
    val_dataset = WindowedDataset.from_windows(val_windows)
    test_dataset = WindowedDataset.from_windows(test_windows)

    logger.info(f"Train windows: {len(train_dataset)}")
    logger.info(f"Val windows: {len(val_dataset)}")
    logger.info(f"Test windows: {len(test_dataset)}")

    # Save datasets
    train_dataset.save(processed_dir / "train_dataset.pt")
    val_dataset.save(processed_dir / "val_dataset.pt")
    test_dataset.save(processed_dir / "test_dataset.pt")

    logger.info("Data preparation completed")

    return train_dataset, val_dataset, test_dataset


def run_pipeline(
    args: argparse.Namespace,
    configs: dict,
    train_dataset: WindowedDataset,
    val_dataset: WindowedDataset,
    test_dataset: WindowedDataset,
) -> dict:
    """Run the complete 4-phase training pipeline."""
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Determine which phases to run
    phases_to_run = args.phases
    run_phase_1 = phases_to_run in ["all", "1", "1-2", "1-3"]
    run_phase_2 = phases_to_run in ["all", "2", "1-2", "1-3"]
    run_phase_3 = phases_to_run in ["all", "3", "1-3"]
    run_phase_4 = phases_to_run in ["all", "4"]

    # Phase 1: JEPA Encoder Pretraining
    if run_phase_1:
        logger.info("=" * 60)
        logger.info("PHASE 1: JEPA Encoder Pretraining")
        logger.info("=" * 60)

        encoder, predictor = run_phase1(
            config_path=args.config,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=output_dir,
            seed=args.seed,
        )

        # Save phase 1 checkpoint
        phase1_ckpt = output_dir / "phase1" / "best_model.pt"
        logger.info(f"Phase 1 checkpoint saved to {phase1_ckpt}")
        results["phase1"] = {"checkpoint": str(phase1_ckpt)}

    else:
        # Load existing checkpoint
        phase1_ckpt = output_dir / "phase1" / "best_model.pt"
        if not phase1_ckpt.exists():
            raise FileNotFoundError(f"Phase 1 checkpoint not found: {phase1_ckpt}")

        ckpt = torch.load(phase1_ckpt, map_location=device)
        encoder = CHARMJEPAEncoder(
            input_channels=8,
            hidden_dim=configs["model"].get("hidden_dim", 64),
            latent_dim=configs["model"].get("latent_dim", 64),
            latent_length=configs["model"].get("latent_length", 16),
        )
        encoder.load_state_dict(ckpt["encoder"])
        encoder.to(device)
        encoder.eval()

        predictor = JEPAPredictor(
            context_length=12,
            target_length=4,
            latent_dim=configs["model"].get("latent_dim", 64),
            hidden_dim=configs["model"].get("predictor_hidden", 256),
        )
        predictor.load_state_dict(ckpt["predictor"])
        predictor.to(device)
        predictor.eval()

        logger.info("Loaded Phase 1 checkpoint")

    # Phase 2: Expert Training
    if run_phase_2:
        logger.info("=" * 60)
        logger.info("PHASE 2: Expert Training with HEM")
        logger.info("=" * 60)

        experts = run_phase2(
            config_path=args.config,
            encoder=encoder,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=output_dir,
            seed=args.seed,
        )

        # Save phase 2 checkpoint
        phase2_ckpt = output_dir / "phase2" / "best_model.pt"
        logger.info(f"Phase 2 checkpoint saved to {phase2_ckpt}")
        results["phase2"] = {"checkpoint": str(phase2_ckpt)}

    else:
        # Load existing checkpoint
        phase2_ckpt = output_dir / "phase2" / "best_model.pt"
        if not phase2_ckpt.exists():
            raise FileNotFoundError(f"Phase 2 checkpoint not found: {phase2_ckpt}")

        ckpt = torch.load(phase2_ckpt, map_location=device)
        experts = MixtureOfSpecialists(
            num_experts=configs["model"].get("num_experts", 6),
            latent_dim=configs["model"].get("latent_dim", 64),
            hidden_dim=configs["model"].get("expert_hidden", 128),
            lstm_layers=configs["model"].get("lstm_layers", 2),
            dropout=configs["model"].get("dropout", 0.2),
            context_length=12,
            target_length=4,
        )
        experts.load_state_dict(ckpt["experts"])
        experts.to(device)
        experts.eval()

        logger.info("Loaded Phase 2 checkpoint")

    # Phase 3: Router Training
    if run_phase_3:
        logger.info("=" * 60)
        logger.info("PHASE 3: Router Training")
        logger.info("=" * 60)

        from src.training.train_phase3 import run_phase3

        router = run_phase3(
            config_path=args.config,
            encoder=encoder,
            experts=experts,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            output_dir=output_dir,
            seed=args.seed,
        )

        phase3_ckpt = output_dir / "phase3" / "best_model.pt"
        logger.info(f"Phase 3 checkpoint saved to {phase3_ckpt}")
        results["phase3"] = {"checkpoint": str(phase3_ckpt)}

    else:
        phase3_ckpt = output_dir / "phase3" / "best_model.pt"
        if phase3_ckpt.exists():
            ckpt = torch.load(phase3_ckpt, map_location=device)
            router = HierarchicalMemoryRouter(
                latent_dim=configs["model"].get("latent_dim", 64),
                hidden_dim=configs["model"].get("router_hidden", 128),
                num_macros=configs["model"].get("num_macros", 4),
                num_experts=configs["model"].get("num_experts", 6),
            )
            router.load_state_dict(ckpt["router"])
            router.to(device)
            router.eval()
            logger.info("Loaded Phase 3 checkpoint")
        else:
            logger.warning("Phase 3 checkpoint not found, skipping router")
            router = None

    # Phase 4: Threshold Calibration
    if run_phase_4:
        logger.info("=" * 60)
        logger.info("PHASE 4: Threshold Calibration")
        logger.info("=" * 60)

        from src.training.train_phase4 import run_phase4

        scorer, calibration_results = run_phase4(
            config_path=args.config,
            encoder=encoder,
            experts=experts,
            router=router,
            val_dataset=val_dataset,
            output_dir=output_dir,
            device=device,
        )

        phase4_ckpt = output_dir / "phase4" / "scorer.pt"
        torch.save(
            {
                "scorer": scorer.state_dict(),
                "calibration": calibration_results,
            },
            phase4_ckpt,
        )
        logger.info(f"Phase 4 calibration saved to {phase4_ckpt}")
        results["phase4"] = {
            "checkpoint": str(phase4_ckpt),
            "threshold": float(calibration_results.get("threshold", 0.5)),
            "weights": calibration_results.get("weights", {}),
        }

    else:
        phase4_ckpt = output_dir / "phase4" / "scorer.pt"
        if phase4_ckpt.exists():
            ckpt = torch.load(phase4_ckpt, map_location=device)
            scorer = CalibratedAnomalyScorer(
                num_experts=configs["model"].get("num_experts", 6),
                latent_dim=configs["model"].get("latent_dim", 64),
            )
            scorer.load_state_dict(ckpt["scorer"])
            scorer.to(device)
            scorer.eval()
            logger.info("Loaded Phase 4 scorer")
        else:
            logger.warning("Phase 4 checkpoint not found")
            scorer = None

    # Save final combined checkpoint
    final_ckpt = {
        "encoder": encoder.state_dict(),
        "predictor": predictor.state_dict() if predictor else None,
        "experts": experts.state_dict(),
        "router": router.state_dict() if router else None,
        "scorer": scorer.state_dict() if scorer else None,
        "config": configs,
        "results": results,
        "timestamp": datetime.now().isoformat(),
    }

    final_path = output_dir / "final_model.pt"
    torch.save(final_ckpt, final_path)
    logger.info(f"Final model checkpoint saved to {final_path}")

    return results


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Setup logging
    log_dir = Path(args.output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=log_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    global logger
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("HMA-JEPA-MoS Anomaly Detection Pipeline")
    logger.info("=" * 60)
    logger.info(f"Start time: {datetime.now().isoformat()}")
    logger.info(f"Seed: {args.seed}")
    logger.info(f"Phases: {args.phases}")

    # Set seeds
    set_all_seeds(args.seed)

    # Load configs
    configs = load_configs(args)

    # Prepare data
    train_dataset, val_dataset, test_dataset = prepare_data(
        configs=configs,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        skip_preprocessing=args.skip_preprocessing,
    )

    # Run pipeline
    results = run_pipeline(
        args=args,
        configs=configs,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
    )

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info(f"End time: {datetime.now().isoformat()}")
    logger.info("=" * 60)

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE SUMMARY")
    print("=" * 60)
    for phase, info in results.items():
        print(f"\n{phase.upper()}:")
        for key, value in info.items():
            print(f"  {key}: {value}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
