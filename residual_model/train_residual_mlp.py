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


def train_one_epoch(model, dataloader, optimizer, device):
    import torch
    import torch.nn.functional as F

    model.train()
    total_loss = 0.0
    total_count = 0
    for batch in dataloader:
        force_history = batch["force_history"].to(device, non_blocking=True)
        other_input = batch["other_input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        pred = model(force_history, other_input)
        loss = F.mse_loss(pred, target)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = int(target.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_count += batch_size
    return total_loss / max(total_count, 1)


def evaluate(model, dataloader, device):
    import torch
    import torch.nn.functional as F

    if dataloader is None:
        return None
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in dataloader:
            force_history = batch["force_history"].to(device, non_blocking=True)
            other_input = batch["other_input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            pred = model(force_history, other_input)
            loss = F.mse_loss(pred, target)
            batch_size = int(target.shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
    return total_loss / max(total_count, 1)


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

    from residual_model.dataset import ResidualHDF5Dataset
    from residual_model.models import build_model
    from residual_model.train_utils import append_jsonl, save_checkpoint, set_seed, split_indices

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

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

    print(f"dataset samples: {len(dataset)} train={len(train_dataset)} val={0 if val_dataset is None else len(val_dataset)}")
    print(f"force_history_shape={dataset.force_history_shape} other_input_dim={dataset.other_input_dim} target_dim={dataset.target_dim}")
    print(f"device={device} output_dir={output_dir}")

    epochs = int(train_cfg.get("epochs", 100))
    save_every = int(train_cfg.get("save_every", 10))
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        global_step += len(train_loader)

        monitor_loss = train_loss if val_loss is None else val_loss
        is_best = monitor_loss < best_val_loss
        if is_best:
            best_val_loss = monitor_loss

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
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
