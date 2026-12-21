"""Stage 3 smoke tests: end-to-end training loop, two-stage transfer learning, and checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from coverslip.apps.cell_seg import ScratchUNet, TrainConfig, run_training


def test_scratch_unet_training_smoke_and_checkpoint_reload(tmp_path: Path) -> None:
    out_dir = tmp_path / "scratch_run"
    config = TrainConfig(
        manifest_path=None,
        output_dir=str(out_dir),
        model_name="scratch_unet",
        base_channels=8,
        image_size=(64, 64),
        batch_size=2,
        epochs=2,
        num_workers=0,
        device="cpu",
        seed=7,
        synthetic_plates=4,
        synthetic_samples_per_plate=2,
    )

    summary = run_training(config)
    best_ckpt = Path(summary["best_checkpoint"])
    last_ckpt = Path(summary["last_checkpoint"])
    history_path = Path(summary["history_path"])
    split_path = Path(summary["split_path"])

    assert best_ckpt.is_file()
    assert last_ckpt.is_file()
    assert history_path.is_file()
    assert split_path.is_file()
    assert 1 <= summary["best_epoch"] <= 2

    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_groups = set(split_payload["train_groups"])
    val_groups = set(split_payload["val_groups"])
    test_groups = set(split_payload["test_groups"])
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert split_payload["train_sample_ids"]
    assert split_payload["val_sample_ids"]
    assert split_payload["test_sample_ids"]

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 2
    for row in history:
        assert torch.isfinite(torch.tensor(row["train"]["total"]))
        assert torch.isfinite(torch.tensor(row["val"]["loss_total"]))
        assert 0.0 <= row["val"]["dice"] <= 1.0

    # Verify saved checkpoint weights load cleanly into a fresh model for inference.
    payload = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    reloaded = ScratchUNet(in_channels=3, out_channels=2, base_channels=payload["base_channels"])
    reloaded.load_state_dict(payload["model_state_dict"])
    reloaded.eval()

    with torch.inference_mode():
        y = reloaded(torch.randn(1, 3, 64, 64))
    assert y.shape == (1, 2, 64, 64)


def test_resnet_unet_two_stage_transfer_learning_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "resnet_run"
    config = TrainConfig(
        manifest_path=None,
        output_dir=str(out_dir),
        model_name="resnet_unet",
        pretrained=False,  # Offline CI-safe
        image_size=(64, 64),
        batch_size=2,
        epochs=2,
        warmup_epochs=1,  # Epoch 1 frozen encoder, Epoch 2 unfrozen fine-tune
        num_workers=0,
        device="cpu",
        seed=11,
        synthetic_plates=4,
        synthetic_samples_per_plate=2,
    )

    summary = run_training(config)
    assert Path(summary["best_checkpoint"]).is_file()
    history = json.loads(Path(summary["history_path"]).read_text(encoding="utf-8"))
    assert len(history) == 2
