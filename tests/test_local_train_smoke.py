"""End-to-end smoke test: synthesise -> train 1 epoch -> persist checkpoint."""
from pathlib import Path

from sm_crack.local_train import LocalTrainConfig, run


def test_local_train_runs_one_epoch_on_synthetic_data(tmp_path: Path):
    ckpt = tmp_path / "ckpt.pth"
    out = run(LocalTrainConfig(
        data_dir=str(tmp_path / "ds"),
        use_synthetic=True,
        image_size=64,
        epochs=1,
        batch_size=4,
        device="cpu",
        pretrained=False,
        checkpoint=str(ckpt),
    ))
    assert "best_val_f1" in out
    assert ckpt.exists()
