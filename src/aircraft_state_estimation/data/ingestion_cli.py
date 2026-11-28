"""Command-line interface for deterministic OpenSky ingestion."""

from __future__ import annotations

import argparse
from pathlib import Path

from .ingestion import load_ingestion_config, run_ingestion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the four named ingestion artifacts if they already exist",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_ingestion_config(args.config)
    manifest = run_ingestion(config, overwrite=args.overwrite)
    print(f"Source: {manifest['source']}")
    print(f"Normalized rows: {manifest['normalized_rows']:,}")
    print(f"Cleaned rows: {manifest['cleaned_rows']:,}")
    print(f"Artifacts: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
