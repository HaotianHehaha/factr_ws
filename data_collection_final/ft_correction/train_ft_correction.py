#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ft_correction.data import (  # noqa: E402
    ForceJointWindowDataset,
    build_sample_indices,
    compute_normalization,
    load_force_joint_arrays,
)
from ft_correction.models import build_model  # noqa: E402
from ft_correction.train_utils import (  # noqa: E402
    append_jsonl,
    count_parameters,
    resolve_device,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train force correction model from force/joint HDF5 data.")
    parser.add_argument(
        "--config",
        type=Path,
        default=SCRIPT_DIR / "configs" / "tcn_force_correction.yaml",
        help="YAML config path.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.expanduser().open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict config in {path}")
    return cfg


def denormalize_target(y_norm, stats):
    return y_norm * y_norm.new_tensor(stats.target_std) + y_norm.new_tensor(stats.target_mean)


def train_one_epoch(model, dataloader, optimizer, device, grad_clip_norm: float | None):
    import torch
    import torch.nn.functional as F

    model.train()
    total_loss = 0.0
    total_count = 0
    for batch in dataloader:
        x = batch["input"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True)
        pred = model(x)
        loss = F.mse_loss(pred, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip_norm is not None and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
        optimizer.step()
        batch_size = int(x.shape[0])
        total_loss += float(loss.detach().cpu()) * batch_size
        total_count += batch_size
    return {"loss_norm_mse": total_loss / max(total_count, 1), "samples": total_count}


def evaluate(model, dataloader, device, stats):
    import torch
    import torch.nn.functional as F

    labels = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")
    model.eval()
    total_norm_mse = 0.0
    total_count = 0
    pred_chunks = []
    target_chunks = []
    sample_indices = []
    with torch.no_grad():
        for batch in dataloader:
            x = batch["input"].to(device, non_blocking=True)
            y_norm = batch["target"].to(device, non_blocking=True)
            pred_norm = model(x)
            loss = F.mse_loss(pred_norm, y_norm)
            pred_raw = denormalize_target(pred_norm, stats)
            target_raw = batch["target_raw"].to(device, non_blocking=True)
            batch_size = int(x.shape[0])
            total_norm_mse += float(loss.detach().cpu()) * batch_size
            total_count += batch_size
            pred_chunks.append(pred_raw.detach().cpu().numpy())
            target_chunks.append(target_raw.detach().cpu().numpy())
            sample_indices.append(batch["sample_index"].detach().cpu().numpy())

    if total_count == 0:
        return {"loss_norm_mse": float("nan"), "samples": 0}, None

    pred = np.concatenate(pred_chunks, axis=0)
    target = np.concatenate(target_chunks, axis=0)
    indices = np.concatenate(sample_indices, axis=0)
    error = pred - target
    mse_axis = np.mean(np.square(error), axis=0)
    mae_axis = np.mean(np.abs(error), axis=0)
    metrics: dict[str, Any] = {
        "loss_norm_mse": total_norm_mse / total_count,
        "raw_mse": float(np.mean(np.square(error))),
        "raw_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "raw_mae": float(np.mean(np.abs(error))),
        "samples": int(total_count),
        "axis": {
            label: {
                "mse": float(mse_axis[idx]),
                "rmse": float(np.sqrt(mse_axis[idx])),
                "mae": float(mae_axis[idx]),
            }
            for idx, label in enumerate(labels)
        },
    }
    predictions = {"sample_index": indices, "pred": pred, "target": target, "error": error}
    return metrics, predictions


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]

    try:
        import torch
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Training requires PyTorch in the active environment.") from exc

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))

    output_dir = Path(train_cfg["output_dir"]).expanduser()
    run_dir = output_dir / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, run_dir / "config.yaml")

    history = int(data_cfg.get("history", 64))
    arrays = load_force_joint_arrays(
        h5_paths=data_cfg["h5_paths"],
        input_keys=list(data_cfg["input_keys"]),
        target_key=str(data_cfg["target_key"]),
        time_key=str(data_cfg.get("time_key", "time/timestamp_us")),
    )
    train_indices, val_indices = build_sample_indices(
        arrays,
        history=history,
        validation_last_s=float(data_cfg.get("validation_last_s", 15.0)),
    )
    stats = compute_normalization(
        arrays,
        train_indices=train_indices,
        history=history,
        eps=float(data_cfg.get("normalize_eps", 1e-6)),
    )
    save_json(run_dir / "normalization.json", stats.to_dict())

    train_dataset = ForceJointWindowDataset(arrays, train_indices, history, stats)
    val_dataset = ForceJointWindowDataset(arrays, val_indices, history, stats)

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 256)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("batch_size", 256)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model_cfg = dict(model_cfg)
    input_dim = int(arrays.features.shape[1])
    target_dim = int(arrays.target.shape[1])
    if "input_dim" in model_cfg and int(model_cfg["input_dim"]) != input_dim:
        raise ValueError(f"model.input_dim={model_cfg['input_dim']} does not match data input dim {input_dim}")
    if "output_dim" in model_cfg and int(model_cfg["output_dim"]) != target_dim:
        raise ValueError(f"model.output_dim={model_cfg['output_dim']} does not match data target dim {target_dim}")
    model_cfg["input_dim"] = input_dim
    model_cfg["output_dim"] = target_dim
    model = build_model(model_cfg, history=history).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )

    run_meta = {
        "device": str(device),
        "parameters": count_parameters(model),
        "history": history,
        "input_dim": input_dim,
        "target_dim": target_dim,
        "train_samples": int(train_indices.shape[0]),
        "val_samples": int(val_indices.shape[0]),
        "files": arrays.file_paths,
    }
    save_json(run_dir / "run_meta.json", run_meta)
    print(f"Run dir: {run_dir}")
    print(run_meta)

    best_val = float("inf")
    best_epoch = -1
    epochs = int(train_cfg.get("epochs", 100))
    grad_clip_norm = train_cfg.get("grad_clip_norm", None)
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, grad_clip_norm)
        val_metrics, _ = evaluate(model, val_loader, device, stats)
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        append_jsonl(run_dir / "metrics.jsonl", row)
        print(
            f"epoch={epoch:04d} "
            f"train_norm_mse={train_metrics['loss_norm_mse']:.6f} "
            f"val_norm_mse={val_metrics['loss_norm_mse']:.6f} "
            f"val_raw_rmse={val_metrics['raw_rmse']:.6f}"
        )

        if val_metrics["loss_norm_mse"] < best_val:
            best_val = float(val_metrics["loss_norm_mse"])
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_cfg": model_cfg,
                    "data_cfg": data_cfg,
                    "stats": stats.to_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                run_dir / "best.pt",
            )

    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    final_val_metrics, predictions = evaluate(model, val_loader, device, stats)
    save_json(
        run_dir / "final_metrics.json",
        {"best_epoch": best_epoch, "best_val_norm_mse": best_val, "val": final_val_metrics},
    )
    if predictions is not None:
        np.savez_compressed(run_dir / "validation_predictions.npz", **predictions)
    print(f"Best epoch: {best_epoch}, best val norm MSE: {best_val:.6f}")
    print(f"Saved outputs to {run_dir}")


if __name__ == "__main__":
    main()
