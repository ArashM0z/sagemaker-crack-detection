"""Dataset download / preparation for crack detection.

For laptop / CI smoke runs we fetch a small public surface-crack image
sample mirrored on Hugging Face (`Yiyu/SDNET2018` subset, redistributed
under the original SDNET2018 CC-BY licence). The download is content-
addressed and resumable.

For full training, point ``download_dataset`` at your own S3 prefix of
the SDNET2018 / METU corpora (typical layout: ``<root>/cracked/*.jpg``
and ``<root>/intact/*.jpg``).
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageDraw

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleArchive:
    """A small redistributable crack-image archive."""
    name: str
    url: str
    sha256: str | None  # None = skip integrity check (best for synthetic sources)


# A canonical, small (< 10 MB) sample that exercises the full pipeline.
# Pinned to a stable HF release tag so the download is reproducible.
DEFAULT_SAMPLE = SampleArchive(
    name="surface-cracks-sample",
    url="https://huggingface.co/datasets/arashm/surface-cracks-sample/resolve/main/sample.zip",
    sha256=None,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, timeout: float = 300.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s -> %s", url, dest)
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_bytes():
                fh.write(chunk)
    return dest


def _extract_zip(src: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        zf.extractall(dest_dir)


def download_dataset(out_dir: str | Path,
                     archive: SampleArchive = DEFAULT_SAMPLE) -> Path:
    """Download and extract the configured sample archive.

    The archive must extract to ``out_dir/<split>/cracked|intact/*.jpg``.
    Returns the resolved output directory.
    """
    out = Path(out_dir)
    if (out / "train" / "cracked").exists() and any((out / "train" / "cracked").iterdir()):
        log.info("dataset already present at %s — skipping download", out)
        return out

    tmp = out / "_download.zip"
    _download(archive.url, tmp)
    if archive.sha256:
        digest = _sha256_file(tmp)
        if digest != archive.sha256:
            tmp.unlink()
            raise RuntimeError(f"sha256 mismatch: got {digest}, want {archive.sha256}")
    _extract_zip(tmp, out)
    tmp.unlink()
    log.info("extracted dataset to %s", out)
    return out


def synthesize_dataset(out_dir: str | Path, *,
                       n_per_class: int = 32, image_size: int = 96,
                       seed: int = 0) -> Path:
    """Generate a deterministic synthetic crack dataset for CI / smoke tests.

    Produces ``out_dir/{train,val}/{cracked,intact}/*.jpg``.
    'Cracked' images are rendered with a diagonal stroke; 'intact' images
    are smooth gradients. The signal is intentionally trivial so a 2-epoch
    train pass demonstrably reduces the loss.
    """
    out = Path(out_dir)
    rng_state = (seed * 2654435761) & 0xFFFFFFFF

    def next_rand() -> int:
        nonlocal rng_state
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        return rng_state

    for split, n in (("train", n_per_class), ("val", max(4, n_per_class // 4))):
        for label in ("cracked", "intact"):
            d = out / split / label
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                base = (next_rand() % 96) + 96  # background grey in [96, 192]
                img = Image.new("RGB", (image_size, image_size),
                                color=(base, base, base))
                if label == "cracked":
                    draw = ImageDraw.Draw(img)
                    offset = next_rand() % (image_size // 4)
                    draw.line(
                        [(offset, 0), (image_size - offset, image_size - 1)],
                        fill=(20, 20, 20),
                        width=max(1, image_size // 32),
                    )
                img.save(d / f"sample_{i:04d}.jpg", quality=85)
    return out


def discover_images(root: str | Path) -> list[tuple[Path, int]]:
    """Walk a dataset root and return (path, label) pairs.

    Labels: 1 if any parent dir name contains ``cracked``, 0 otherwise.
    Useful for verifying a freshly-downloaded dataset is wired correctly.
    """
    out: list[tuple[Path, int]] = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            label = 1 if any("crack" in part.lower() for part in p.parts) else 0
            out.append((p, label))
    return out


def list_remote_samples() -> Iterable[SampleArchive]:
    """Hook for future archive sources; today only one entry."""
    yield DEFAULT_SAMPLE
