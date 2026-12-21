"""PyTorch training & validation loop for cell segmentation (`ScratchUNet` & `ResNetUNet`).

Core PyTorch concepts demonstrated in this module:
1. `model.train()` vs `model.eval()` + `torch.inference_mode()`:
   - Training mode updates BatchNorm running mean/var and enables Dropout.
   - Eval mode freezes BatchNorm statistics and disables Dropout; `inference_mode()` turns off
     autograd graph tracking so validation uses less memory and runs faster.
2. Standard 5-step training beat inside each batch:
   zero_grad -> forward -> compute loss -> backward -> optimizer.step().
3. Two-stage transfer learning for `ResNetUNet`:
   - Phase 1 (warmup): freeze pretrained encoder, train randomly initialized decoder first.
   - Phase 2 (fine-tune): unfreeze encoder and use a smaller learning rate on backbone layers.
4. Checkpoint saving: save `best.pt` (by validation Dice) + `last.pt` + `history.json`,
   and `split.json` recording exact train/val group IDs for leakage audits.
5. Apple MPS notes: we train in float32 (no CUDA-only AMP) and keep `num_workers=0` by
   default on macOS to avoid fork/spawn issues with MPS contexts.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from coverslip.apps.cell_seg.data import (
    build_dataloaders,
    generate_synthetic_dataset,
    group_train_val_test_split,
    load_manifest,
)
from coverslip.apps.cell_seg.losses import DualHeadSegmentationLoss
from coverslip.apps.cell_seg.metrics import (
    compute_segmentation_metrics,
    extract_cell_instances,
)
from coverslip.apps.cell_seg.models import ResNetUNet, ScratchUNet, count_parameters
from coverslip.core.device import get_device, seed_everything

ModelName = Literal["scratch_unet", "resnet_unet"]


@dataclass
class TrainConfig:
    """Hyperparameters and paths for a single cell_seg training run."""

    manifest_path: str | None = None
    output_dir: str = "artifacts/cell_seg_run"
    model_name: ModelName = "scratch_unet"
    pretrained: bool = True
    base_channels: int = 32
    image_size: tuple[int, int] = (256, 256)
    batch_size: int = 8
    epochs: int = 10
    warmup_epochs: int = 2
    lr: float = 1e-3
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    num_workers: int = 0
    device: str | None = None
    seed: int = 42
    # Used only when `manifest_path` is None (quick synthetic experiment).
    synthetic_plates: int = 12
    synthetic_samples_per_plate: int = 10


def build_model(config: TrainConfig) -> nn.Module:
    """Instantiate the requested segmentation architecture."""
    if config.model_name == "scratch_unet":
        return ScratchUNet(
            in_channels=3,
            out_channels=2,
            base_channels=config.base_channels,
        )
    if config.model_name == "resnet_unet":
        return ResNetUNet(out_channels=2, pretrained=config.pretrained)
    raise ValueError(f"Unsupported model_name: {config.model_name}")


def _build_optimizer_and_scheduler(
    model: nn.Module,
    config: TrainConfig,
    remaining_epochs: int,
    *,
    differential_lr: bool,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Create AdamW optimizer and CosineAnnealingLR scheduler for the current training phase."""
    if differential_lr and isinstance(model, ResNetUNet):
        param_groups = model.parameter_groups(
            encoder_lr=config.encoder_lr,
            decoder_lr=config.lr,
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, remaining_epochs),
        eta_min=1e-6,
    )
    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: DualHeadSegmentationLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Run one full pass over the training DataLoader and update model weights."""
    model.train()  # Enable BatchNorm updates and Dropout.

    running = {"total": 0.0, "bce": 0.0, "dice": 0.0, "dist": 0.0}
    num_batches = 0

    for batch in loader:
        # Move tensors from CPU RAM to target device (MPS / CUDA / CPU).
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        dist_maps = batch["dist_map"].to(device, non_blocking=True)

        # 1) Clear previous batch's gradients (`set_to_none=True` saves memory writes).
        optimizer.zero_grad(set_to_none=True)

        # 2) Forward pass: compute raw 2-channel logits (B, 2, H, W).
        logits = model(images)

        # 3) Compute multi-task loss (BCE + SoftDice + SmoothL1 distance map).
        loss, breakdown = criterion(logits, masks, dist_maps)

        # 4) Backward pass: autograd computes d(loss)/d(param) for all trainable weights.
        loss.backward()

        # Clip gradient norm to stabilize early training and encoder unfreezing.
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        # 5) Optimizer step: update weights using the computed gradients.
        optimizer.step()

        for key in running:
            running[key] += breakdown[key]
        num_batches += 1

    if num_batches == 0:
        raise ValueError(
            "Training DataLoader produced 0 batches. Check batch_size and dataset size."
        )

    return {k: v / num_batches for k, v in running.items()}


def validate(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: DualHeadSegmentationLoss,
    device: torch.device,
    *,
    compute_counting_mae: bool = True,
) -> dict[str, float]:
    """Evaluate model on the validation DataLoader without tracking gradients."""
    model.eval()  # Freeze BatchNorm running stats and disable Dropout.

    running_loss = {"total": 0.0, "bce": 0.0, "dice": 0.0, "dist": 0.0}
    running_seg = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    abs_count_errors: list[float] = []
    num_batches = 0

    # `inference_mode()` disables gradient tracking and view-versioning for faster evaluation.
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            dist_maps = batch["dist_map"].to(device, non_blocking=True)

            logits = model(images)
            _, breakdown = criterion(logits, masks, dist_maps)
            seg_scores = compute_segmentation_metrics(logits[:, 0:1, :, :], masks)

            for key in running_loss:
                running_loss[key] += breakdown[key]
            for key in running_seg:
                running_seg[key] += seg_scores[key]
            num_batches += 1

            if compute_counting_mae:
                probs = torch.sigmoid(logits).cpu().numpy()  # (B, 2, H, W)
                true_counts = batch["cell_count"].tolist()
                for idx, true_count in enumerate(true_counts):
                    _, detected_cells = extract_cell_instances(
                        mask_prob=probs[idx, 0],
                        dist_prob=probs[idx, 1],
                    )
                    abs_count_errors.append(abs(len(detected_cells) - int(true_count)))

    if num_batches == 0:
        raise ValueError("Validation DataLoader produced 0 batches.")

    metrics = {f"loss_{k}": v / num_batches for k, v in running_loss.items()}
    for k, v in running_seg.items():
        metrics[k] = v / num_batches

    if compute_counting_mae and abs_count_errors:
        metrics["counting_mae"] = float(np.mean(abs_count_errors))
    return metrics


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    config: TrainConfig,
    epoch: int,
    val_metrics: dict[str, float],
) -> None:
    """Persist model weights + metadata so inference plugins can load them reliably."""
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": config.model_name,
        "base_channels": config.base_channels,
        "image_size": list(config.image_size),
        "epoch": epoch,
        "val_metrics": val_metrics,
        "config": asdict(config),
    }
    torch.save(payload, path)


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Execute the complete training pipeline and return summary + artifact paths."""
    seed_everything(config.seed)
    device = get_device(config.device)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Prepare manifest: use provided dataset or generate a fresh synthetic dataset.
    if config.manifest_path is None:
        manifest_path = generate_synthetic_dataset(
            output_dir=out_dir / "synthetic_data",
            num_plates=config.synthetic_plates,
            samples_per_plate=config.synthetic_samples_per_plate,
            image_size=config.image_size[0],
            seed=config.seed,
        )
    else:
        manifest_path = Path(config.manifest_path)

    records = load_manifest(manifest_path)
    train_records, val_records, test_records = group_train_val_test_split(
        records,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
    )

    # Persist the exact leakage-free split for reproducibility, evaluation, and audit.
    # Train updates weights; val chooses the best checkpoint; test is reserved for one final
    # unbiased evaluation after training finishes.
    split_path = out_dir / "split.json"
    train_groups = sorted({r.group_id for r in train_records})
    val_groups = sorted({r.group_id for r in val_records})
    test_groups = sorted({r.group_id for r in test_records})
    assert set(train_groups).isdisjoint(val_groups), "Data leakage between train/val groups!"
    assert set(train_groups).isdisjoint(test_groups), "Data leakage between train/test groups!"
    assert set(val_groups).isdisjoint(test_groups), "Data leakage between val/test groups!"
    split_payload = {
        "manifest_path": str(manifest_path),
        "seed": config.seed,
        "val_ratio": config.val_ratio,
        "test_ratio": config.test_ratio,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": test_groups,
        "train_sample_ids": [r.sample_id for r in train_records],
        "val_sample_ids": [r.sample_id for r in val_records],
        "test_sample_ids": [r.sample_id for r in test_records],
    }
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    train_loader, val_loader = build_dataloaders(
        train_records=train_records,
        val_records=val_records,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        device_type=device.type,
        seed=config.seed,
    )

    # 2) Build model, loss, and initial optimizer.
    model = build_model(config).to(device)
    criterion = DualHeadSegmentationLoss()

    use_two_stage = (
        isinstance(model, ResNetUNet)
        and config.warmup_epochs > 0
        and config.epochs > config.warmup_epochs
    )
    if use_two_stage:
        assert isinstance(model, ResNetUNet)
        model.freeze_encoder()
        optimizer, scheduler = _build_optimizer_and_scheduler(
            model, config, remaining_epochs=config.warmup_epochs, differential_lr=False
        )
    else:
        optimizer, scheduler = _build_optimizer_and_scheduler(
            model,
            config,
            remaining_epochs=config.epochs,
            differential_lr=isinstance(model, ResNetUNet),
        )

    param_counts = count_parameters(model)
    print(
        f"[Coverslip Train] model={config.model_name} device={device.type} "
        f"train={len(train_records)} val={len(val_records)} test={len(test_records)} "
        f"params={param_counts['trainable']:,}/{param_counts['total']:,}"
    )

    best_dice = -1.0
    best_epoch = 0
    best_ckpt_path = out_dir / "best.pt"
    last_ckpt_path = out_dir / "last.pt"
    history_path = out_dir / "history.json"
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        # Transition from Phase 1 (frozen encoder warmup) to Phase 2 (end-to-end fine-tuning).
        if use_two_stage and epoch == config.warmup_epochs + 1:
            assert isinstance(model, ResNetUNet)
            model.unfreeze_encoder()
            optimizer, scheduler = _build_optimizer_and_scheduler(
                model,
                config,
                remaining_epochs=config.epochs - config.warmup_epochs,
                differential_lr=True,
            )
            unfrozen = count_parameters(model)
            print(
                f"[Coverslip Train] Epoch {epoch}: unfroze ResNet encoder "
                f"(trainable={unfrozen['trainable']:,}, encoder_lr={config.encoder_lr})"
            )

        t0 = time.perf_counter()
        train_losses = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=config.grad_clip,
        )
        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            compute_counting_mae=True,
        )
        scheduler.step()
        elapsed_s = time.perf_counter() - t0

        epoch_record = {
            "epoch": epoch,
            "elapsed_s": round(elapsed_s, 3),
            "lr": float(optimizer.param_groups[-1]["lr"]),
            "train": train_losses,
            "val": val_metrics,
        }
        history.append(epoch_record)

        val_dice = val_metrics["dice"]
        is_best = val_dice > best_dice
        if is_best:
            best_dice = val_dice
            best_epoch = epoch
            _save_checkpoint(best_ckpt_path, model, config, epoch, val_metrics)

        _save_checkpoint(last_ckpt_path, model, config, epoch, val_metrics)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        mae_str = (
            f" mae={val_metrics['counting_mae']:.2f}" if "counting_mae" in val_metrics else ""
        )
        best_tag = " *best*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{config.epochs:02d} ({elapsed_s:.1f}s) | "
            f"train_loss={train_losses['total']:.4f} | "
            f"val_loss={val_metrics['loss_total']:.4f} | "
            f"val_dice={val_dice:.4f} val_iou={val_metrics['iou']:.4f}"
            f"{mae_str}{best_tag}"
        )

    return {
        "best_epoch": best_epoch,
        "best_dice": best_dice,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history_path": str(history_path),
        "split_path": str(split_path),
        "final_val_metrics": history[-1]["val"],
    }


def _parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train Coverslip cell segmentation U-Net models."
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to dataset manifest.csv.")
    parser.add_argument("--output-dir", type=str, default="artifacts/cell_seg_run")
    parser.add_argument(
        "--model",
        type=str,
        default="scratch_unet",
        choices=["scratch_unet", "resnet_unet"],
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-plates", type=int, default=12)
    parser.add_argument("--synthetic-samples-per-plate", type=int, default=10)

    args = parser.parse_args()
    return TrainConfig(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        model_name=args.model,
        pretrained=not args.no_pretrained,
        base_channels=args.base_channels,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        device=args.device,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
        synthetic_plates=args.synthetic_plates,
        synthetic_samples_per_plate=args.synthetic_samples_per_plate,
    )


def main() -> None:
    config = _parse_args()
    summary = run_training(config)
    print(
        f"[Coverslip Train] Done. Best epoch={summary['best_epoch']} "
        f"val_dice={summary['best_dice']:.4f} -> {summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
