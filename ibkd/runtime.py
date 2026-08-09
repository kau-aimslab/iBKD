"""Shared runtime utilities required by the main iBKD experiment.

This file contains only the model, data-loader, evaluation, checkpoint, and
learning-rate utilities used by iBKD. It is extracted from the repository's
audited shared training runtime so this package does not need to
include implementations of competing methods.
"""

from __future__ import annotations

import argparse
import importlib
import os
import random
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR100
from torchvision.transforms import InterpolationMode


TIMM_VERSION = "1.0.27"
STUDENT_MODELS = {"deit_ti": "deit_tiny_patch16_224"}
STUDENT_PRETRAINED_MODELS = {
    "deit_ti": "deit_tiny_patch16_224.fb_in1k",
}
STUDENT_PRETRAINED_SOURCES = {
    "deit_ti": "timm/deit_tiny_patch16_224.fb_in1k",
}
NUM_CLASSES = {"cifar100": 100}
VANILLA_TOP1 = {"cifar100": {"deit_ti": 65.08}}
TEACHER_IMAGE_SIZE = 32
STUDENT_IMAGE_SIZE = 224
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STUDENT_NORMALIZATION = {"cifar100": (CIFAR100_MEAN, CIFAR100_STD)}


def log(message: str = "") -> None:
    print(message, flush=True)


def ensure_timm() -> Any:
    try:
        timm = importlib.import_module("timm")
    except ModuleNotFoundError:
        log(f"[BOOT] timm not found; installing timm=={TIMM_VERSION}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", f"timm=={TIMM_VERSION}"]
        )
        timm = importlib.import_module("timm")
        log("[BOOT] timm installation completed")
    if timm.__version__ != TIMM_VERSION:
        log(
            f"[BOOT][WARN] expected timm={TIMM_VERSION}, found "
            f"timm={timm.__version__}; the model API may differ"
        )
    return timm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def student_view_to_teacher_view(
    images: torch.Tensor,
    dataset: str = "cifar100",
) -> torch.Tensor:
    """Preserve crop/flip geometry while adapting size and normalization."""

    normalization_mean, normalization_std = STUDENT_NORMALIZATION[dataset]
    student_mean = images.new_tensor(normalization_mean).view(1, 3, 1, 1)
    student_std = images.new_tensor(normalization_std).view(1, 3, 1, 1)
    teacher_mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    teacher_std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    pixels = images * student_std + student_mean
    pixels = F.interpolate(
        pixels,
        size=(TEACHER_IMAGE_SIZE, TEACHER_IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    return (pixels - teacher_mean) / teacher_std


def create_grad_scaler(enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled: bool) -> Any:
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast("cuda")
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast()


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def top1_correct(logits: torch.Tensor, targets: torch.Tensor) -> int:
    return int((logits.argmax(dim=1) == targets).sum().item())


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(amp_enabled):
            logits = model(images)
        correct += top1_correct(logits, targets)
        total += targets.size(0)
    return 100.0 * correct / max(1, total)


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def public_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def build_main_loaders_with_final_test(
    args: argparse.Namespace,
    device: torch.device,
    timm: Any,
) -> tuple[Any, Any, Any | None]:
    """Build the data loaders used by the main iBKD protocol."""

    train_transform = timm.data.create_transform(
        input_size=(3, STUDENT_IMAGE_SIZE, STUDENT_IMAGE_SIZE),
        is_training=True,
        color_jitter=0.4,
        auto_augment="rand-m9-mstd0.5-inc1",
        re_prob=0.25,
        re_mode="pixel",
        re_count=1,
        interpolation="bicubic",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )
    interpolation = (
        InterpolationMode.BILINEAR
        if getattr(args, "eval_interpolation", "bilinear") == "bilinear"
        else InterpolationMode.BICUBIC
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize(
                (STUDENT_IMAGE_SIZE, STUDENT_IMAGE_SIZE),
                interpolation=interpolation,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    if args.dataset != "cifar100":
        raise ValueError("This submission package supports CIFAR-100 only.")

    from teachers.train_teacher_cifar100 import ensure_cifar100

    log(f"[DATA] CIFAR-100 root={args.data_dir.expanduser().resolve()}")
    ensure_cifar100(args.data_dir)
    train_dataset: Dataset[Any] = CIFAR100(
        root=args.data_dir,
        train=True,
        transform=train_transform,
        download=False,
    )
    test_dataset: Dataset[Any] = CIFAR100(
        root=args.data_dir,
        train=False,
        transform=test_transform,
        download=False,
    )
    final_test_dataset: Dataset[Any] | None = None
    split_description = "train:official_train eval:official_test"

    if args.smoke:
        generator = torch.Generator().manual_seed(args.seed)
        train_indexes = torch.randperm(len(train_dataset), generator=generator)[
            : min(args.smoke_train_samples, len(train_dataset))
        ]
        test_generator = torch.Generator().manual_seed(args.seed + 1)
        test_indexes = torch.randperm(len(test_dataset), generator=test_generator)[
            : min(args.smoke_test_samples, len(test_dataset))
        ]
        train_dataset = Subset(train_dataset, train_indexes.tolist())
        test_dataset = Subset(test_dataset, test_indexes.tolist())
        if final_test_dataset is not None:
            final_generator = torch.Generator().manual_seed(args.seed + 2)
            final_indexes = torch.randperm(
                len(final_test_dataset), generator=final_generator
            )[: min(args.smoke_test_samples, len(final_test_dataset))]
            final_test_dataset = Subset(final_test_dataset, final_indexes.tolist())

    def seed_worker(worker_id: int) -> None:
        del worker_id
        random.seed(torch.initial_seed() % (2**32))

    loader_generator = torch.Generator().manual_seed(args.seed)
    common = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=loader_generator,
        **common,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )
    final_test_loader = (
        DataLoader(
            final_test_dataset,
            batch_size=args.eval_batch_size,
            shuffle=False,
            drop_last=False,
            **common,
        )
        if final_test_dataset is not None
        else None
    )
    log(
        f"[DATA] train_samples={len(train_dataset)} "
        f"selection_samples={len(test_dataset)} "
        f"final_test_samples="
        f"{0 if final_test_dataset is None else len(final_test_dataset)}"
    )
    log(
        f"[DATA] student_image=224 teacher_image={args.teacher_image_size} "
        f"train_batch={args.batch_size} eval_batch={args.eval_batch_size} "
        f"num_workers={args.num_workers} drop_last_train=True "
        f"smoke={args.smoke} split={split_description}"
    )
    return train_loader, test_loader, final_test_loader


def build_loaders(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Any, Any]:
    train_loader, test_loader, _ = build_main_loaders_with_final_test(
        args,
        device,
        ensure_timm(),
    )
    return train_loader, test_loader


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    planned_epochs: int,
    lr: float,
    min_lr: float,
    warmup_epochs: int,
    warmup_factor: float,
) -> Any:
    from timm.scheduler import CosineLRScheduler

    return CosineLRScheduler(
        optimizer,
        t_initial=planned_epochs,
        lr_min=min_lr,
        warmup_t=warmup_epochs,
        warmup_lr_init=lr * warmup_factor,
    )
