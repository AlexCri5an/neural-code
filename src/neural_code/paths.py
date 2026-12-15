"""Shared project-root paths for installed CLI commands."""

from pathlib import Path

#resolve paths from the project, not the shell's current directory
ROOT = Path(__file__).resolve().parents[2]
