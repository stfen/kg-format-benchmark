"""Facts needed to reproduce a run: code version, packages, hardware and exact inputs."""

import hashlib
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = ("kg-format-benchmark", "torch", "transformers", "pydantic", "pandas")


def environment() -> dict[str, Any]:
    """Python, OS, machine and the versions of the packages that affect results."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {package: _version(package) for package in PACKAGES},
        "git": git_state(),
        "command": sys.argv,
    }


def git_state() -> dict[str, Any] | None:
    """Current commit and whether there are uncommitted changes, or None outside a git repository."""
    try:
        commit = _git("rev-parse", "HEAD")
        changes = _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": bool(changes), "changed_files": changes.splitlines()}


def file_sha256(path: Path) -> str:
    """Checksum of a file, to prove later which exact slice a run used."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*arguments: str) -> str:
    """Run a git command and return its trimmed output."""
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def _version(package: str) -> str | None:
    """Installed version of a package, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
