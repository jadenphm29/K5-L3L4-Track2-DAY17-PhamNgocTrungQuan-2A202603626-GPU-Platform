"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(np.ascontiguousarray(d[f"x_{split}"]))  # uint8 (N, 32, 32, 3)
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

    def __getitems__(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        return self.x[idx], self.y[idx]


def _identity_collate(batch):
    return batch


_MEAN_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess_gpu(x: torch.Tensor, to_half: bool = False, channels_last: bool = False) -> torch.Tensor:
    if x.dtype == torch.uint8:
        # (B, H, W, C) uint8 -> (B, C, IMAGE_SIZE, IMAGE_SIZE)
        x = x.permute(0, 3, 1, 2)
        if not channels_last:
            x = x.contiguous()
        x = x.half().div_(255.0) if to_half else x.float().div_(255.0)
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        key = (x.device, x.dtype)
        stats = _MEAN_CACHE.get(key)
        if stats is None:
            mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            stats = (mean, std)
            _MEAN_CACHE[key] = stats
        mean, std = stats
        x = (x - mean) / std
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
    return x


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("train"),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        collate_fn=_identity_collate,
    )


def infer_loader():
    return torch.utils.data.DataLoader(
        ParcelImages("test"),
        batch_size=INFER_BATCH,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        collate_fn=_identity_collate,
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_tensors = []
    for step, (x, y) in enumerate(loader):
        x = _preprocess_gpu(x.to(device, non_blocking=True), to_half=False, channels_last=False)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_tensors.append(loss.detach())
    losses = [float(t.item()) for t in loss_tensors]
    print(f"  step {len(losses) - 1:4d}  loss {np.mean(losses[-10:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last).half()
    return model


@torch.no_grad()
def infer_step(model, x):
    use_half = next(model.parameters()).dtype == torch.float16
    use_nhwc = next(model.parameters()).is_contiguous(memory_format=torch.channels_last)
    x = _preprocess_gpu(x, to_half=use_half, channels_last=use_nhwc)
    return model(x)
