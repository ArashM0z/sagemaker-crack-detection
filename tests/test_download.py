from pathlib import Path

from sm_crack.download import discover_images, synthesize_dataset


def test_synthesize_creates_balanced_train_val_splits(tmp_path: Path):
    root = synthesize_dataset(tmp_path / "ds", n_per_class=8, image_size=64)
    assert (root / "train" / "cracked").exists()
    assert (root / "train" / "intact").exists()
    assert (root / "val" / "cracked").exists()
    assert (root / "val" / "intact").exists()

    n_train_cracked = len(list((root / "train" / "cracked").iterdir()))
    n_train_intact = len(list((root / "train" / "intact").iterdir()))
    assert n_train_cracked == 8 and n_train_intact == 8


def test_discover_images_labels_cracked_directories(tmp_path: Path):
    root = synthesize_dataset(tmp_path / "ds", n_per_class=4, image_size=32)
    pairs = discover_images(root)
    cracked = [p for p, lbl in pairs if lbl == 1]
    intact = [p for p, lbl in pairs if lbl == 0]
    assert len(cracked) > 0 and len(intact) > 0
    assert all("cracked" in str(p).lower() for p in cracked)
    assert all("intact" in str(p).lower() for p in intact)
