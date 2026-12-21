"""Offline evaluation for trained cell_seg checkpoints.

Loads `best.pt`, reuses the exact validation split from `split.json` (so no leakage and
reproducible comparisons), and reports:
- Pixel segmentation: Dice / IoU / Precision / Recall (overall and per modality)
- Instance counting: Counting MAE (overall and per modality)
- Visual audit panels saved as PNGs under `artifacts/eval_samples/`:
  original | ground-truth mask | predicted mask | separated instance map.

Usage:
    uv run python -m coverslip.apps.cell_seg.evaluate \
        --checkpoint artifacts/.../best.pt --output-dir artifacts/eval_runs/resnet
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from coverslip.apps.cell_seg.data import (
    CellSegmentationDataset,
    JointSegmentationTransform,
    SampleRecord,
    load_manifest,
)
from coverslip.apps.cell_seg.metrics import extract_cell_instances
from coverslip.apps.cell_seg.models import ResNetUNet, ScratchUNet
from coverslip.core.device import get_device

# Deterministic bright palette for instance visualization (RGB).
_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
]


def _modality_of(group_id: str) -> str:
    """Map fine-grained group_id to a coarse microscopy modality bucket."""
    for prefix in ("fluorescence_dark", "histology_stained", "brightfield_light"):
        if group_id.startswith(prefix):
            return prefix
    return "synthetic"


def _load_model_from_checkpoint(checkpoint_path: str | Path) -> tuple[torch.nn.Module, dict]:
    """Rebuild the architecture (without downloading pretrained weights) and load weights."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model_name = payload["model_name"]
    out_channels = 2
    if model_name == "scratch_unet":
        model = ScratchUNet(
            in_channels=3,
            out_channels=out_channels,
            base_channels=int(payload.get("base_channels", 32)),
        )
    elif model_name == "resnet_unet":
        # pretrained=False: weights come from the checkpoint, never the network.
        model = ResNetUNet(out_channels=out_channels, pretrained=False)
    else:
        raise ValueError(f"Unsupported model_name in checkpoint: {model_name}")
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def _records_from_split(
    manifest_path: Path, split_payload: dict[str, Any], split_name: str = "val"
) -> list[SampleRecord]:
    """Return SampleRecords matching the recorded IDs for `val` or `test`."""
    if split_name not in {"val", "test"}:
        raise ValueError(f"split_name must be 'val' or 'test', got {split_name!r}")
    key = f"{split_name}_sample_ids"
    if key not in split_payload:
        if split_name == "test":
            raise ValueError("split.json has no test_sample_ids (legacy two-way split).")
        raise ValueError("split.json is missing val_sample_ids.")
    records = load_manifest(manifest_path)
    # Preserve the exact order recorded at split time.
    by_id = {r.sample_id: r for r in records}
    return [by_id[sample_id] for sample_id in split_payload[key] if sample_id in by_id]


def _normalize_to_uint8(image_tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet standardization for visual inspection (H, W, 3) uint8."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    arr = image_tensor.numpy() * std + mean
    return np.clip(arr.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)


def _colorize_instances(instance_map: np.ndarray) -> np.ndarray:
    """Render integer instance IDs as a deterministic RGB map with dark background."""
    rgb = np.zeros((*instance_map.shape, 3), dtype=np.uint8)
    for cell_id in np.unique(instance_map):
        if cell_id == 0:
            continue
        rgb[instance_map == cell_id] = _PALETTE[(int(cell_id) - 1) % len(_PALETTE)]
    return rgb


def _save_eval_panel(
    path: Path,
    image_u8: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    pred_instances: np.ndarray,
) -> None:
    """Compose a 4-column visual audit image using PIL (no plotting dependency)."""
    gt_rgb = np.stack([(gt_mask > 0).astype(np.uint8) * 255] * 3, axis=-1)
    pred_rgb = np.stack([(pred_mask > 0).astype(np.uint8) * 255] * 3, axis=-1)
    inst_rgb = _colorize_instances(pred_instances)
    panel = np.concatenate([image_u8, gt_rgb, pred_rgb, inst_rgb], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(path)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    output_dir: str | Path = "artifacts/eval_samples",
    *,
    batch_size: int = 8,
    device: str | None = None,
    num_visual_samples: int = 6,
    manifest_override: str | Path | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Evaluate a checkpoint on its val or held-out test split and save metrics + samples."""
    ckpt_path = Path(checkpoint_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, payload = _load_model_from_checkpoint(ckpt_path)
    torch_device = get_device(device)
    model.to(torch_device)

    split_path = ckpt_path.parent / "split.json"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Missing split.json next to checkpoint ({split_path}); "
            "rerun training with split saving."
        )
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    manifest_path = Path(manifest_override or split_payload["manifest_path"])
    if not manifest_path.is_file():
        # Allow moving a run directory: look for manifest relative to the checkpoint's sibling.
        candidate = ckpt_path.parent / "synthetic_data" / "manifest.csv"
        if candidate.is_file():
            manifest_path = candidate
        else:
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    val_records = _records_from_split(manifest_path, split_payload, split_name=split)
    if not val_records:
        raise ValueError(f"{split} split resolved to 0 samples.")

    image_size = tuple(payload.get("image_size", [256, 256]))
    transform = JointSegmentationTransform(
        image_size=(int(image_size[0]), int(image_size[1])),
        augment=False,
        normalize=True,
    )
    dataset = CellSegmentationDataset(val_records, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    per_image: list[dict[str, Any]] = []
    # Track which validation images were visually saved (pick a modality-diverse subset).
    saved_modalities: set[str] = set()
    saved_count = 0

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(torch_device)
            logits = model(images).cpu()
            probs = torch.sigmoid(logits).numpy()  # (B, 2, H, W)
            sample_ids = batch["sample_id"]
            group_ids = batch["group_id"]
            batch_modalities = batch.get("modality")
            true_counts = batch["cell_count"].tolist()

            for idx, sample_id in enumerate(sample_ids):
                mask_prob = probs[idx, 0]
                dist_prob = probs[idx, 1]
                instance_map, cells = extract_cell_instances(mask_prob, dist_prob)
                true_count = int(true_counts[idx])
                pred_count = len(cells)
                gt_mask = batch["mask"][idx, 0].numpy()
                pred_mask = mask_prob >= 0.5
                # Per-image pixel metrics for the modality breakdown.
                gt_binary = gt_mask > 0.5
                tp = float(np.logical_and(pred_mask, gt_binary).sum())
                fp = float(np.logical_and(pred_mask, ~gt_binary).sum())
                fn = float(np.logical_and(~pred_mask, gt_binary).sum())
                image_dice = (2.0 * tp + 1e-6) / (2.0 * tp + fp + fn + 1e-6)
                image_iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
                image_precision = (tp + 1e-6) / (tp + fp + 1e-6)
                image_recall = (tp + 1e-6) / (tp + fn + 1e-6)
                modality = (
                    str(batch_modalities[idx])
                    if batch_modalities is not None
                    else _modality_of(str(group_ids[idx]))
                )
                per_image.append(
                    {
                        "sample_id": str(sample_id),
                        "group_id": str(group_ids[idx]),
                        "modality": modality,
                        "dice": float(image_dice),
                        "iou": float(image_iou),
                        "precision": float(image_precision),
                        "recall": float(image_recall),
                        "true_count": true_count,
                        "pred_count": pred_count,
                        "abs_count_error": abs(pred_count - true_count),
                        "mean_confidence": float(
                            np.mean([c.mean_confidence for c in cells])
                        )
                        if cells
                        else 0.0,
                    }
                )

                # Save a small modality-diverse audit panel (up to num_visual_samples).
                if saved_count < num_visual_samples and (
                    modality not in saved_modalities or saved_count < 2
                ):
                    image_u8 = _normalize_to_uint8(batch["image"][idx])
                    _save_eval_panel(
                        out_dir / f"sample_{saved_count:02d}_{sample_id}.png",
                        image_u8,
                        gt_mask,
                        pred_mask,
                        instance_map,
                    )
                    saved_modalities.add(modality)
                    saved_count += 1

    def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"num_samples": 0.0}
        return {
            "num_samples": float(len(rows)),
            "dice": float(np.mean([r["dice"] for r in rows])),
            "iou": float(np.mean([r["iou"] for r in rows])),
            "precision": float(np.mean([r["precision"] for r in rows])),
            "recall": float(np.mean([r["recall"] for r in rows])),
            "counting_mae": float(np.mean([r["abs_count_error"] for r in rows])),
            "mean_true_count": float(np.mean([r["true_count"] for r in rows])),
            "mean_pred_count": float(np.mean([r["pred_count"] for r in rows])),
        }

    by_modality: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_image:
        by_modality[row["modality"]].append(row)

    # Mean pixel metrics over the whole validation set (rounded, from batch metrics).
    overall = _aggregate(per_image)
    # Include the exact mean of batch-level IoU/precision/recall from validation semantics.
    report = {
        "checkpoint": str(ckpt_path),
        "model_name": payload["model_name"],
        "split": split,
        "epoch": payload.get("epoch"),
        "checkpoint_val_metrics": payload.get("val_metrics", {}),
        "overall": overall,
        "by_modality": {
            modality: _aggregate(rows) for modality, rows in sorted(by_modality.items())
        },
        "per_sample": per_image,
        "visual_samples_dir": str(out_dir),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained cell_seg checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/eval_samples")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-visual-samples", type=int, default=6)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    report = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device=args.device,
        num_visual_samples=args.num_visual_samples,
        manifest_override=args.manifest,
        split=args.split,
    )
    summary = {k: report[k] for k in ("model_name", "split", "epoch", "overall", "by_modality")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
