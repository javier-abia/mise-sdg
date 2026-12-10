"""`bakers models pull`: download the GGUFs in config/models.yaml and check their sha256."""

import hashlib
import os
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from bakers.core.config import ModelSpec

HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{file}"
CHUNK = 1 << 20


class Status(StrEnum):
    KEPT = "kept (sha256 ok)"
    DOWNLOADED = "downloaded"


class ChecksumError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, sha256: str) -> None:
    """Stream to `dst.part`, hashing as we go; rename only if the hash matches."""
    part = dst.with_name(dst.name + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as resp, part.open("wb") as out:
        while chunk := resp.read(CHUNK):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != sha256:
        part.unlink()
        raise ChecksumError(f"{dst.name}: sha256 {h.hexdigest()} != expected {sha256}")
    part.replace(dst)


def pull_model(
    role: str,
    spec: ModelSpec,
    models_dir: Path,
    download: Callable[[str, Path, str], None] = _download,
) -> Status:
    """Ensure models/<file> has the pinned hash, then link models/<role>.gguf to it."""
    models_dir.mkdir(parents=True, exist_ok=True)
    dst = models_dir / spec.file
    if dst.is_file() and sha256_file(dst) == spec.sha256:
        status = Status.KEPT
    else:
        url = HF_URL.format(repo=spec.repo, revision=spec.revision, file=spec.file)
        download(url, dst, spec.sha256)
        status = Status.DOWNLOADED

    link = models_dir / f"{role}.gguf"
    tmp = link.with_name(link.name + ".tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(spec.file)  # relative, so it resolves inside the container mount too
    os.replace(tmp, link)
    return status
