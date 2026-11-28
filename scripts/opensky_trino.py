#!/usr/bin/env python3
"""Launch the workspace Trino CLI with the official OpenSky connection settings."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRINO_CLI = PROJECT_ROOT / ".tools" / "trino"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    if not TRINO_CLI.is_file():
        raise SystemExit(
            "Trino CLI is not installed. Run: ./scripts/install_trino_cli.sh"
        )

    username = os.getenv("OPENSKY_TRINO_USERNAME", "").strip()
    if not username:
        raise SystemExit(
            "Set OPENSKY_TRINO_USERNAME in .env to your lowercase OpenSky "
            "website username."
        )
    if username != username.lower():
        raise SystemExit("OPENSKY_TRINO_USERNAME must be lowercase.")

    command = [
        str(TRINO_CLI),
        f"--user={username}",
        "--server=https://trino.opensky-network.org",
        "--external-authentication",
        "--catalog=minio",
        "--schema=osky",
        *sys.argv[1:],
    ]
    os.execv(TRINO_CLI, command)


if __name__ == "__main__":
    main()
