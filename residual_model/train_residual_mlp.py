#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual MLP on FACTR intervention residual samples.")
    parser.add_argument(
        "--config",
        type=Path,
        default=SCRIPT_DIR / "configs" / "residual_mlp.yaml",
        help="YAML config path.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.expanduser().open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict config in {path}")
    return cfg


def compute_dual_head_loss(outputs, delta_target, gate_target, loss_cfg):
    import torch
    import torch.nn.functional as F

    delta_pred = outputs["delta"]
    gate_logit = outputs["gate_logit"]
    delta_loss_on_all = bool(loss_cfg.get("delta_loss_on_all", True))
    if delta_loss_on_all:
        delta_loss = F.mse_loss(delta_pred, delta_target)
    else:
        per_sample = F.mse_loss(delta_pred, delta_target, reduction="none").mean(dim=1, keepdim=True)
        mask = gate_target >= 0.5
        delta_loss = per_sample[mask].mean() if torch.any(mask) else per_sample.mean() * 0.0
    gate_loss = F.binary_cross_entropy_with_logits(gate_logit, gate_target)
    loss = (
        float(loss_cfg.get("delta_weight", 1.0)) * delta_loss
        + float(loss_cfg.get("gate_weight", 1.0)) * gate_loss
    )
    with torch.no_grad():
        gate_prob = torch.sigmoid(gate_logit)
        gate_acc = ((gate_prob >= 0.5) == (gate_target >= 0.5)).float().mean()
    return loss, {
        "loss": loss,
        "delta_loss": delta_loss,
        "gate_loss": gate_loss,
        "gate_acc": gate_acc,
    }


def train_one_epoch(model, dataloader, optimizer, device, loss_cfg):
    model.train()
    totals = {"loss": 0.0, "delta_loss": 0.0, "gate_loss": 0.0, "gate_acc": 0.0}
    total_count = 0
    for batch in dataloader:
        force_history = batch["force_history"].to(device, non_blocking=True)
        other_input = batch["other_input"].to(device, non_blocking=True)
        delta_target = batch["delta_target"].to(device, non_blocking=True)
        gate_target = batch["gate_target"].to(device, non_blocking=True)

        outputs = model(force_history, other_input)
        loss, metrics = compute_dual_head_loss(outputs, delta_target, gate_target, loss_cfg)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = int(delta_target.shape[0])
        for key in totals:
            totals[key] += float(metrics[key].detach().cpu()) * batch_size
        total_count += batch_size
    return {key: value / max(total_count, 1) for key, value in totals.items()}


def evaluate(model, dataloader, device, loss_cfg):
    import torch

    if dataloader is None:
        return None
    model.eval()
    totals = {"loss": 0.0, "delta_loss": 0.0, "gate_loss": 0.0, "gate_acc": 0.0}
    total_count = 0
    with torch.no_grad():
        for batch in dataloader:
            force_history = batch["force_history"].to(device, non_blocking=True)
            other_input = batch["other_input"].to(device, non_blocking=True)
            delta_target = batch["delta_target"].to(device, non_blocking=True)
            gate_target = batch["gate_target"].to(device, non_blocking=True)
            outputs = model(force_history, other_input)
            _, metrics = compute_dual_head_loss(outputs, delta_target, gate_target, loss_cfg)
            batch_size = int(delta_target.shape[0])
            for key in totals:
                totals[key] += float(metrics[key].detach().cpu()) * batch_size
            total_count += batch_size
    return {key: value / max(total_count, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Training requires PyTorch in the active environment. "
            "Run this script with a Python environment that has torch installed."
        ) from exc

    from residual_model.dataset import ResidualHDF5Dataset
    from residual_model.models import build_model
    from residual_model.train_utils import append_jsonl, save_checkpoint, set_seed, split_indices

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    loss_cfg = cfg.get("loss", {})

    seed = int(data_cfg.get("seed", train_cfg.get("seed", 42)))
    set_seed(seed)

    dataset = ResidualHDF5Dataset(
        sample_h5=data_cfg["sample_h5"],
        stats_json=data_cfg["stats_json"],
        normalize_eps=float(data_cfg.get("normalize_eps", 1e-6)),
    )
    train_idx, val_idx = split_indices(
        len(dataset),
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=seed,
    )
    train_dataset = Subset(dataset, train_idx.tolist())
    val_dataset = Subset(dataset, val_idx.tolist()) if val_idx.size > 0 else None

    device_cfg = str(train_cfg.get("device", "auto"))
    if device_cfg == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Config requested {device}, but torch.cuda.is_available() is false")
    model = build_model(
        model_cfg,
        other_input_dim=dataset.other_input_dim,
        output_dim=dataset.target_dim,
    ).to(device)

    batch_size = int(train_cfg.get("batch_size", 128))
    num_workers = int(train_cfg.get("num_workers", 4))
    pin_memory = bool(train_cfg.get("pin_memory", device.type == "cuda"))
    train_sampler = None
    train_shuffle = True
    if bool(data_cfg.get("balanced_sampling", True)):
        weights = dataset.balanced_sampling_weights(train_idx)
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=num_workers > 0,
        )

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=float(train_cfg.get("lr", 3.0e-4)),
        betas=tuple(train_cfg.get("betas", [0.9, 0.999])),
        eps=float(train_cfg.get("eps", 1.0e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-6)),
    )

    output_dir = Path(train_cfg.get("output_dir", SCRIPT_DIR / "outputs" / time.strftime("%Y%m%d_%H%M%S")))
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"
    used_config_path = output_dir / "used_config.yaml"
    with used_config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    shutil.copy2(args.config.expanduser().resolve(), output_dir / "source_config.yaml")

    print(
        f"dataset samples: {len(dataset)} positives={dataset.positive_count} negatives={dataset.negative_count} "
        f"train={len(train_dataset)} val={0 if val_dataset is None else len(val_dataset)} "
        f"balanced_sampling={train_sampler is not None}"
    )
    print(f"force_history_shape={dataset.force_history_shape} other_input_dim={dataset.other_input_dim} target_dim={dataset.target_dim}")
    print(f"device={device} output_dir={output_dir}")

    epochs = int(train_cfg.get("epochs", 100))
    save_every = int(train_cfg.get("save_every", 10))
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, loss_cfg)
        val_metrics = evaluate(model, val_loader, device, loss_cfg)
        global_step += len(train_loader)

        train_loss = float(train_metrics["loss"])
        val_loss = None if val_metrics is None else float(val_metrics["loss"])
        monitor_loss = train_loss if val_loss is None else val_loss
        is_best = monitor_loss < best_val_loss
        if is_best:
            best_val_loss = monitor_loss

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "train_delta_loss": float(train_metrics["delta_loss"]),
            "train_gate_loss": float(train_metrics["gate_loss"]),
            "train_gate_acc": float(train_metrics["gate_acc"]),
            "val_loss": val_loss,
            "val_delta_loss": None if val_metrics is None else float(val_metrics["delta_loss"]),
            "val_gate_loss": None if val_metrics is None else float(val_metrics["gate_loss"]),
            "val_gate_acc": None if val_metrics is None else float(val_metrics["gate_acc"]),
            "best_val_loss": best_val_loss,
            "elapsed_s": time.time() - start,
        }
        append_jsonl(log_path, row)
        print(json.dumps(row))

        save_checkpoint(
            output_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            config=cfg,
        )
        if is_best:
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                config=cfg,
            )
        if save_every > 0 and epoch % save_every == 0:
            save_checkpoint(
                output_dir / f"epoch_{epoch:06d}.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_val_loss=best_val_loss,
                config=cfg,
            )


if __name__ == "__main__":
    main()
