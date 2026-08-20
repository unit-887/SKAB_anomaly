#!/usr/bin/env python3
"""
Download SKAB dataset from GitHub.

Usage:
    python scripts/download_skab.py --output data/raw
"""

import argparse
import logging
from pathlib import Path
import zipfile
import urllib.request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_skab(output_dir: str) -> None:
    """Download SKAB dataset."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # SKAB repository URL
    repo_url = "https://github.com/waico/SKAB/archive/refs/heads/master.zip"
    zip_path = output_path / "SKAB-master.zip"
    
    logger.info(f"Downloading SKAB dataset from {repo_url}")
    
    try:
        urllib.request.urlretrieve(repo_url, zip_path)
        logger.info(f"Downloaded to {zip_path}")
        
        # Extract
        logger.info("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_path)
        
        # Move files to correct location
        extracted_dir = output_path / "SKAB-master"
        if extracted_dir.exists():
            for subdir in ["anomaly-free", "valve1", "valve2", "other"]:
                src = extracted_dir / subdir
                if src.exists():
                    dst = output_path / subdir
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in src.glob("*.csv"):
                        f.rename(dst / f.name)
            
            # Cleanup
            import shutil
            shutil.rmtree(extracted_dir)
            zip_path.unlink()
        
        logger.info(f"Dataset ready at {output_path}")
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SKAB dataset")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    args = parser.parse_args()
    download_skab(args.output)
