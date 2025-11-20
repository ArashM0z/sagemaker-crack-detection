from pathlib import Path

import pytest
from torchvision import transforms

from sm_crack.data import CrackDataset
from sm_crack.download import synthesize_dataset


def test_crack_dataset_loads_images_and_labels(tmp_path: Path):
    root = synthesize_dataset(tmp_path / "ds", n_per_class=4, image_size=64)
    ds = CrackDataset(root / "train", transform=transforms.ToTensor())
    assert len(ds) == 8
    image, label = ds[0]
    assert image.shape[0] == 3
    assert label in (0, 1)


def test_crack_dataset_raises_when_root_is_empty(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        CrackDataset(tmp_path / "empty")
