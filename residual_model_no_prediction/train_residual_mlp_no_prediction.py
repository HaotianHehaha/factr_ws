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
    parser = argparse.ArgumentParser(
        description="Train no-force-prediction residual MLP on FACTR intervention residual samples."
    )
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


def train_step(model, batch, optimizer, device, loss_cfg):
    force_history = batch["force_history"].to(device, non_blocking=True)
    other_input = batch["other_input"].to(device, non_blocking=True)
    delta_target = batch["delta_target"].to(device, non_blocking=True)
    gate_target = batch["gate_target"].to(device, non_blocking=True)

    outputs = model(force_history, other_input)
    loss, metrics = compute_dual_head_loss(outputs, delta_target, gate_target, loss_cfg)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    return metrics, int(delta_target.shape[0])


def merge_batches(pos_batch, neg_batch):
    import torch

    merged = {}
    for key in pos_batch.keys():
        pos_value = pos_batch[key]
        neg_value = neg_batch[key]
        if torch.is_tensor(pos_value):
            merged[key] = torch.cat([pos_value, neg_value], dim=0)
        else:
            merged[key] = [*pos_value, *neg_value]
    return merged


def next_or_restart(iterator, dataloader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(dataloader)
        return next(iterator), iterator


def empty_train_totals() -> dict[str, float]:
    return {"loss": 0.0, "delta_loss": 0.0, "gate_loss": 0.0, "gate_acc": 0.0}


def finalize_train_totals(totals: dict[str, float], total_count: int, steps: int) -> dict[str, float]:
    out = {key: value / max(total_count, 1) for key, value in totals.items()}
    out["steps"] = int(steps)
    out["samples"] = int(total_count)
    return out


def train_one_epoch(model, dataloader, optimizer, device, loss_cfg):
    model.train()
    totals = empty_train_totals()
    total_count = 0
    steps = 0
    for batch in dataloader:
        metrics, batch_size = train_step(model, batch, optimizer, device, loss_cfg)
        for key in totals:
            totals[key] += float(metrics[key].detach().cpu()) * batch_size
        total_count += batch_size
        steps += 1
    return finalize_train_totals(totals, total_count, steps)


def train_one_epoch_balanced(model, pos_dataloader, neg_dataloader, optimizer, device, loss_cfg):
    model.train()
    totals = empty_train_totals()
    total_count = 0
    steps = 0
    neg_iter = iter(neg_dataloader)
    for pos_batch in pos_dataloader:
        neg_batch, neg_iter = next_or_restart(neg_iter, neg_dataloader)
        batch = merge_batches(pos_batch, neg_batch)
        metrics, batch_size = train_step(model, batch, optimizer, device, loss_cfg)
        for key in totals:
            totals[key] += float(metrics[key].detach().cpu()) * batch_size
        total_count += batch_size
        steps += 1
    return finalize_train_totals(totals, total_count, steps)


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
    out = {key: value / max(total_count, 1) for key, value in totals.items()}
    out["steps"] = int(len(dataloader))
    out["samples"] = int(total_count)
    return out


def main() -> None:
    args = parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader, Subset
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Training requires PyTorch in the active environment. "
            "Run this script with a Python environment that has torch installed."
        ) from exc

    from residual_model_no_prediction.dataset import ResidualNoPredictionHDF5Dataset
    from residual_model_no_prediction.models import build_model
    from residual_model_no_prediction.train_utils import append_jsonl, save_checkpoint, set_seed, split_indices

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    loss_cfg = cfg.get("loss", {})

    seed = int(data_cfg.get("seed", train_cfg.get("seed", 42)))
    set_seed(seed)

    dataset = ResidualNoPredictionHDF5Dataset(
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
    train_labels = dataset.gate_target.reshape(-1)[train_idx]
    train_pos_idx = train_idx[train_labels >= 0.5]
    train_neg_idx = train_idx[train_labels < 0.5]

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
    if batch_size < 2:
        raise ValueError(f"training.batch_size must be at least 2, got {batch_size}")
    num_workers = int(train_cfg.get("num_workers", 4))
    pin_memory = bool(train_cfg.get("pin_memory", device.type == "cuda"))
    use_balanced_batches = bool(data_cfg.get("balanced_sampling", True))
    train_loader = None
    train_pos_loader = None
    train_neg_loader = None
    pos_batch_size = batch_size // 2
    neg_batch_size = batch_size - pos_batch_size
    if use_balanced_batches:
        if train_pos_idx.size == 0 or train_neg_idx.size == 0:
            raise ValueError(
                "Balanced batch training requires both intervention and non-intervention samples "
                f"in the train split, got positives={train_pos_idx.size}, negatives={train_neg_idx.size}"
            )
        train_pos_dataset = Subset(dataset, train_pos_idx.tolist())
        train_neg_dataset = Subset(dataset, train_neg_idx.tolist())
        train_pos_loader = DataLoader(
            train_pos_dataset,
            batch_size=pos_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=num_workers > 0,
        )
        train_neg_loader = DataLoader(
            train_neg_dataset,
            batch_size=neg_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=len(train_neg_dataset) >= neg_batch_size,
            persistent_workers=num_workers > 0,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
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
        f"train_pos={train_pos_idx.size} train_neg={train_neg_idx.size} "
        f"balanced_batches={use_balanced_batches}"
    )
    if use_balanced_batches:
        print(
            f"balanced batch sizes: positive={pos_batch_size} negative={neg_batch_size}; "
            "an epoch ends when the positive/intervention loader is exhausted"
        )
    print(f"force_history_shape={dataset.force_history_shape} other_input_dim={dataset.other_input_dim} target_dim={dataset.target_dim}")
    print(f"device={device} output_dir={output_dir}")

    epochs = int(train_cfg.get("epochs", 100))
    save_every = int(train_cfg.get("save_every", 10))
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        if use_balanced_batches:
            train_metrics = train_one_epoch_balanced(
                model,
                train_pos_loader,
                train_neg_loader,
                optimizer,
                device,
                loss_cfg,
            )
        else:
            train_metrics = train_one_epoch(model, train_loader, optimizer, device, loss_cfg)
        val_metrics = evaluate(model, val_loader, device, loss_cfg)
        global_step += int(train_metrics["steps"])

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
            "train_steps": int(train_metrics["steps"]),
            "train_samples": int(train_metrics["samples"]),
            "val_loss": val_loss,
            "val_delta_loss": None if val_metrics is None else float(val_metrics["delta_loss"]),
            "val_gate_loss": None if val_metrics is None else float(val_metrics["gate_loss"]),
            "val_gate_acc": None if val_metrics is None else float(val_metrics["gate_acc"]),
            "val_steps": None if val_metrics is None else int(val_metrics["steps"]),
            "val_samples": None if val_metrics is None else int(val_metrics["samples"]),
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
