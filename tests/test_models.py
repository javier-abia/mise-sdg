import hashlib
from pathlib import Path

import pytest

from bakers.core.config import ModelSpec
from bakers.core.models import ChecksumError, Status, _download, pull_model

pytestmark = pytest.mark.unit
BLOB = b"fake gguf"


def _spec(blob: bytes = BLOB) -> ModelSpec:
    return ModelSpec(
        repo="org/repo",
        revision="a" * 40,
        file="m-Q8_0.gguf",
        sha256=hashlib.sha256(blob).hexdigest(),
    )


def _serve(blob: bytes):
    """A `download` that writes `blob` through the real hash check."""
    calls: list[str] = []

    def download(url: str, dst: Path, sha256: str) -> None:
        calls.append(url)
        src = dst.with_name("src.bin")
        src.write_bytes(blob)
        _download(src.as_uri(), dst, sha256)

    return download, calls


def test_pull_downloads_links_then_keeps(tmp_path: Path) -> None:
    download, calls = _serve(BLOB)
    assert pull_model("embed", _spec(), tmp_path, download) is Status.DOWNLOADED
    assert calls == [f"https://huggingface.co/org/repo/resolve/{'a' * 40}/m-Q8_0.gguf"]
    link = tmp_path / "embed.gguf"
    assert link.is_symlink() and link.readlink() == Path("m-Q8_0.gguf")
    assert link.read_bytes() == BLOB

    assert pull_model("embed", _spec(), tmp_path, download) is Status.KEPT
    assert len(calls) == 1


def test_pull_rejects_bad_hash_and_leaves_nothing(tmp_path: Path) -> None:
    download, _ = _serve(b"tampered")
    with pytest.raises(ChecksumError, match=r"m-Q8_0\.gguf"):
        pull_model("embed", _spec(), tmp_path, download)
    assert not (tmp_path / "m-Q8_0.gguf").exists()
    assert not (tmp_path / "m-Q8_0.gguf.part").exists()
    assert not (tmp_path / "embed.gguf").exists()


def test_corrupt_local_file_is_redownloaded(tmp_path: Path) -> None:
    (tmp_path / "m-Q8_0.gguf").write_bytes(b"truncated")
    download, calls = _serve(BLOB)
    assert pull_model("llm", _spec(), tmp_path, download) is Status.DOWNLOADED
    assert len(calls) == 1
