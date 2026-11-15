"""Download raw benchmark files once into the raw data directory."""

from collections.abc import Mapping
from pathlib import Path

import requests

CHUNK_SIZE = 1 << 20
TIMEOUT_SECONDS = 600
LFS_POINTER_PREFIX = b"version https://git-lfs"


def download(files: Mapping[str, str], raw_dir: Path) -> None:
    """Download every `relative path -> URL` in `files` into `raw_dir`, skipping files that already exist.

    Each file is streamed to `<name>.part` and renamed once complete, so an interrupted download
    is retried on the next run. Raises `RuntimeError` when the server returns a Git LFS pointer
    instead of the file content.
    """
    for relative_path, url in files.items():
        path = raw_dir / relative_path
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {relative_path} ...", flush=True)
        partial_path = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=TIMEOUT_SECONDS) as response, open(partial_path, "wb") as output:
            response.raise_for_status()
            for index, chunk in enumerate(response.iter_content(CHUNK_SIZE)):
                if index == 0 and chunk.startswith(LFS_POINTER_PREFIX):
                    raise RuntimeError(f"got a Git LFS pointer instead of data for {url}")
                output.write(chunk)
        partial_path.replace(path)
