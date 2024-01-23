"""Combined SDNET2018 + METU concrete-cracks dataset."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class CrackDataset(Dataset):
    """Binary crack classification.

    Expects: <root>/cracked/*.jpg and <root>/intact/*.jpg
    """

    def __init__(self, root: Path, transform=None) -> None:
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for p in root.rglob("*.jpg"):
            label = 1 if "cracked" in p.parent.name.lower() else 0
            self.samples.append((p, label))
        if not self.samples:
            raise FileNotFoundError(f"No images found under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label
