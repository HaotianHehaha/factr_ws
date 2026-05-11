from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def make_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.1)
    raise ValueError(f"Unsupported activation: {name}")


def load_ft_encoder_class(module_path: str | Path):
    module_path = Path(module_path).expanduser().resolve()
    if not module_path.exists():
        raise FileNotFoundError(module_path)
    spec = importlib.util.spec_from_file_location("factr_frozen_ft_encoder_torch", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import FTEncoder from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "FTEncoder"):
        raise AttributeError(f"{module_path} does not define FTEncoder")
    return module.FTEncoder


class FlattenedFTEncoder(nn.Module):
    def __init__(self, ft_encoder: nn.Module, input_dim: int, output_dim: int):
        super().__init__()
        self.ft_encoder = ft_encoder
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)

    def forward(self, force_history: torch.Tensor) -> torch.Tensor:
        x = force_history.reshape(force_history.shape[0], -1)
        return self.ft_encoder(x)


def load_safetensors_prefix(module: nn.Module, checkpoint: str | Path, key_prefix: str, strict: bool = True) -> None:
    try:
        from safetensors import safe_open
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "safetensors is required to load the frozen FT encoder checkpoint. "
            "Install it in the training environment, e.g. `pip install safetensors`."
        ) from exc

    checkpoint = Path(checkpoint).expanduser().resolve()
    prefix = key_prefix if key_prefix.endswith(".") else f"{key_prefix}."
    filtered = {}
    similar = []
    with safe_open(str(checkpoint), framework="pt", device="cpu") as tensors:
        for key in tensors.keys():
            if key.startswith(prefix):
                filtered[key[len(prefix) :]] = tensors.get_tensor(key).float()
            elif key_prefix in key and len(similar) < 20:
                similar.append(key)
    if not filtered:
        raise KeyError(f"No checkpoint keys found with prefix {prefix!r}. Similar keys: {similar}")
    module.load_state_dict(filtered, strict=strict)


def make_mlp_layers(
    input_dim: int,
    hidden_dims: list[int],
    *,
    activation: str,
    dropout: float,
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    dims = [int(input_dim), *[int(dim) for dim in hidden_dims]]
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(make_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
    return nn.Sequential(*layers), int(dims[-1])


class ResidualMLPPolicy(nn.Module):
    def __init__(
        self,
        ft_encoder: FlattenedFTEncoder,
        other_input_dim: int,
        output_dim: int,
        *,
        force_projection_dim: int = 64,
        shared_hidden_dims: list[int] | None = None,
        delta_head_hidden_dims: list[int] | None = None,
        gate_head_hidden_dims: list[int] | None = None,
        activation: str = "gelu",
        dropout: float = 0.0,
        freeze_ft_encoder: bool = True,
    ):
        super().__init__()
        self.ft_encoder = ft_encoder
        self.freeze_ft_encoder = bool(freeze_ft_encoder)
        if self.freeze_ft_encoder:
            self.ft_encoder.requires_grad_(False)
            self.ft_encoder.eval()

        self.force_projection = nn.Sequential(
            nn.Linear(ft_encoder.output_dim, int(force_projection_dim)),
            make_activation(activation),
        )

        shared_hidden_dims = shared_hidden_dims or [256, 256]
        delta_head_hidden_dims = delta_head_hidden_dims or [256, 256]
        gate_head_hidden_dims = gate_head_hidden_dims or [128, 128]
        trunk_input_dim = int(force_projection_dim) + int(other_input_dim)
        self.shared_mlp, shared_output_dim = make_mlp_layers(
            trunk_input_dim,
            shared_hidden_dims,
            activation=activation,
            dropout=dropout,
        )
        self.delta_head, delta_head_dim = make_mlp_layers(
            shared_output_dim,
            delta_head_hidden_dims,
            activation=activation,
            dropout=dropout,
        )
        self.gate_head, gate_head_dim = make_mlp_layers(
            shared_output_dim,
            gate_head_hidden_dims,
            activation=activation,
            dropout=dropout,
        )
        self.delta_output = nn.Linear(delta_head_dim, int(output_dim))
        self.gate_output = nn.Linear(gate_head_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_ft_encoder:
            self.ft_encoder.eval()
        return self

    def forward(self, force_history: torch.Tensor, other_input: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.freeze_ft_encoder:
            with torch.no_grad():
                ft_feature = self.ft_encoder(force_history)
        else:
            ft_feature = self.ft_encoder(force_history)
        force_feature = self.force_projection(ft_feature)
        shared = self.shared_mlp(torch.cat([force_feature, other_input], dim=-1))
        return {
            "delta": self.delta_output(self.delta_head(shared)),
            "gate_logit": self.gate_output(self.gate_head(shared)),
        }


def build_model(cfg: dict[str, Any], other_input_dim: int, output_dim: int) -> ResidualMLPPolicy:
    ft_cfg = cfg["ft_encoder"]
    input_dim = int(ft_cfg.get("input_dim", 360))
    ft_output_dim = int(ft_cfg.get("output_dim", 256))
    module_path = ft_cfg.get(
        "module_path",
        str(Path(__file__).resolve().parents[1] / "frozen_encoder" / "ft_encoder_torch.py"),
    )
    ft_encoder_type = str(ft_cfg.get("encoder_type", "mlp"))
    ft_encoder_cls = load_ft_encoder_class(module_path)
    raw_ft_encoder = ft_encoder_cls(
        encoder_type=ft_encoder_type,
        input_dim=input_dim,
        output_dim=ft_output_dim,
    )
    checkpoint = ft_cfg.get("checkpoint")
    if checkpoint:
        load_safetensors_prefix(
            raw_ft_encoder,
            checkpoint=checkpoint,
            key_prefix=str(ft_cfg.get("key_prefix", "ft_encoder")),
            strict=bool(ft_cfg.get("strict_load", True)),
        )
    ft_encoder = FlattenedFTEncoder(ft_encoder=raw_ft_encoder, input_dim=input_dim, output_dim=ft_output_dim)

    return ResidualMLPPolicy(
        ft_encoder=ft_encoder,
        other_input_dim=other_input_dim,
        output_dim=output_dim,
        force_projection_dim=int(cfg.get("force_projection", {}).get("output_dim", 64)),
        shared_hidden_dims=list(
            cfg.get("shared_mlp", {}).get(
                "hidden_dims",
                cfg.get("residual_mlp", {}).get("shared_hidden_dims", [256, 256]),
            )
        ),
        delta_head_hidden_dims=list(
            cfg.get("delta_head", {}).get(
                "hidden_dims",
                cfg.get("residual_mlp", {}).get("delta_head_hidden_dims", [256, 256]),
            )
        ),
        gate_head_hidden_dims=list(
            cfg.get("gate_head", {}).get(
                "hidden_dims",
                cfg.get("residual_mlp", {}).get("gate_head_hidden_dims", [128, 128]),
            )
        ),
        activation=str(
            cfg.get("shared_mlp", {}).get(
                "activation",
                cfg.get("residual_mlp", {}).get("activation", "gelu"),
            )
        ),
        dropout=float(
            cfg.get("shared_mlp", {}).get(
                "dropout",
                cfg.get("residual_mlp", {}).get("dropout", 0.0),
            )
        ),
        freeze_ft_encoder=bool(ft_cfg.get("freeze", True)),
    )
