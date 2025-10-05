"""Local (non-SageMaker) training entrypoint.

Wires ``download_dataset`` / ``synthesize_dataset`` -> ``CrackDataset``
-> ResNet-50 with a binary head, and runs a short training loop on CPU
or a single GPU. The SageMaker contract used by ``sm_crack.train`` is
also satisfied — set ``SM_CHANNEL_TRAIN`` etc. and that script takes over.
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms

from sm_crack.data import CrackDataset
from sm_crack.download import download_dataset, synthesize_dataset
from sm_crack.train import build_model, evaluate, focal_loss

log = logging.getLogger(__name__)


@dataclass
class LocalTrainConfig:
    data_dir: str = "data/crack"
    use_synthetic: bool = False
    image_size: int = 224
    epochs: int = 3
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 20260514
    device: str = "auto"  # auto | cpu | cuda
    pretrained: bool = True
    checkpoint: str = "checkpoints/best.pth"


def _device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _transforms(image_size: int, train: bool) -> transforms.Compose:
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize(int(image_size * 1.15)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        norm,
    ])


def _prepare(cfg: LocalTrainConfig) -> Path:
    if cfg.use_synthetic:
        log.info("generating synthetic crack dataset under %s", cfg.data_dir)
        return synthesize_dataset(cfg.data_dir)
    log.info("ensuring real crack dataset is present under %s", cfg.data_dir)
    try:
        return download_dataset(cfg.data_dir)
    except Exception as e:  # noqa: BLE001 - network may be absent
        log.warning("download failed (%s); falling back to synthetic dataset", e)
        return synthesize_dataset(cfg.data_dir)


def run(cfg: LocalTrainConfig) -> dict[str, float]:
    torch.manual_seed(cfg.seed)
    device = _device(cfg.device)
    root = _prepare(cfg)

    train_ds = CrackDataset(root / "train", transform=_transforms(cfg.image_size, True))
    val_ds = CrackDataset(root / "val", transform=_transforms(cfg.image_size, False))
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")

    model = build_model(pretrained=cfg.pretrained).to(device)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr,
                      weight_decay=cfg.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    Path(cfg.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        n = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            opt.zero_grad()
            logits = model(images).squeeze(-1)
            loss = focal_loss(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.detach()) * images.size(0)
            n += images.size(0)
        sched.step()
        avg_loss = running / max(n, 1)
        f1 = evaluate(model, val_loader, device)
        log.info("ep=%02d loss=%.4f val_f1=%.4f (%.1fs)",
                 epoch, avg_loss, f1, time.time() - t0)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), cfg.checkpoint)

    return {"best_val_f1": best_f1}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/crack")
    p.add_argument("--synthetic", action="store_true",
                   help="generate a deterministic synthetic dataset instead of downloading")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--checkpoint", default="checkpoints/best.pth")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = LocalTrainConfig(
        data_dir=args.data_dir, use_synthetic=args.synthetic,
        image_size=args.image_size, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, device=args.device,
        pretrained=not args.no_pretrained, checkpoint=args.checkpoint,
    )
    out = run(cfg)
    for k, v in out.items():
        print(f"{k}={v:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
