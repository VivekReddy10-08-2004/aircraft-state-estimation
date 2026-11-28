"""Command-line interface for archive normalization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .normalize import NormalizationConfig, clean_state_vectors, quality_report
from .sources import load_opensky_archive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize an OpenSky CSV TAR into canonical Parquet"
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--keep-ground", action="store_true", help="Keep on-ground states when cleaning"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = NormalizationConfig(remove_ground_states=not args.keep_ground)
    normalized = load_opensky_archive(args.archive, config=config)
    cleaned = clean_state_vectors(normalized, config=config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_parquet(args.output, index=False)

    if args.clean_output:
        args.clean_output.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(args.clean_output, index=False)

    report_path = args.report or args.output.with_suffix(".quality.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            quality_report(normalized, cleaned=cleaned, config=config),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print(f"Normalized {len(normalized):,} rows -> {args.output}")
    if args.clean_output:
        print(f"Cleaned {len(cleaned):,} rows -> {args.clean_output}")
    print(f"Quality report -> {report_path}")


if __name__ == "__main__":
    main()
