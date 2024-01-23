"""SageMaker training-container entrypoint.

Reads hyper-parameters from environment variables (SageMaker contract),
fine-tunes a ResNet-50 backbone on the combined SDNET2018 + METU corpus,
and emits the best checkpoint to /opt/ml/model.
"""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import torch
import torch.distributed as dist
import wandb
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torchvision import models, transforms

from sm_crack.data import CrackDataset


def build_model(pretrained: bool = True) -> nn.Module:
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    backbone.fc = nn.Linear(backbone.fc.in_features, 1)
    return backbone


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.exp(-bce)
    return ((1 - pt) ** gamma * bce).mean()


def train() -> None:
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    if is_distributed:
        dist.init_process_group(backend="nccl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = CrackDataset(Path(os.environ["SM_CHANNEL_TRAIN"]), transform=train_tf)
    val_ds = CrackDataset(Path(os.environ["SM_CHANNEL_VALIDATION"]), transform=transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]))

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds) if is_distributed else None
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=train_sampler is None,
                              num_workers=8, sampler=train_sampler, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    model = build_model().to(device)
    if is_distributed:
        model = DDP(model, device_ids=[torch.cuda.current_device()])

    optimizer = optim.AdamW(model.parameters(), lr=float(os.environ.get("LR", 1e-4)),
                            weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(os.environ.get("EPOCHS", 20)))

    if rank == 0:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", ""))
        mlflow.start_run()
        wandb.init(project="crack-detect", config={"lr": optimizer.param_groups[0]["lr"]})

    best_f1 = 0.0
    for epoch in range(int(os.environ.get("EPOCHS", 20))):
        model.train()
        if train_sampler:
            train_sampler.set_epoch(epoch)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            optimizer.zero_grad()
            logits = model(images).squeeze(-1)
            loss = focal_loss(logits, labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if rank == 0:
            f1 = evaluate(model, val_loader, device)
            mlflow.log_metric("val_f1", f1, step=epoch)
            wandb.log({"val_f1": f1, "epoch": epoch})
            if f1 > best_f1:
                best_f1 = f1
                torch.save(
                    model.module.state_dict() if is_distributed else model.state_dict(),
                    Path(os.environ.get("SM_MODEL_DIR", ".")) / "model.pth",
                )

    if rank == 0:
        mlflow.end_run()
        wandb.finish()
    if is_distributed:
        dist.destroy_process_group()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    tp = fp = fn = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        preds = (torch.sigmoid(model(images).squeeze(-1)) > 0.5).long()
        tp += int(((preds == 1) & (labels == 1)).sum())
        fp += int(((preds == 1) & (labels == 0)).sum())
        fn += int(((preds == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    return 2 * precision * recall / (precision + recall + 1e-9)


if __name__ == "__main__":
    train()
