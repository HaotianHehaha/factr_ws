from __future__ import annotations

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


class TrainableForceHistoryEncoder(nn.Module):
    """Flattened force-history MLP encoder trained from scratch."""

    def __init__(
        self,
        *,
        input_dim: int = 360,
        output_dim: int = 256,
        hidden_dims: list[int] | None = None,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [256, 256]
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        body, body_dim = make_mlp_layers(
            self.input_dim,
            hidden_dims,
            activation=activation,
            dropout=dropout,
        )
        self.encoder = nn.Sequential(body, nn.Linear(body_dim, self.output_dim))

    def forward(self, force_history: torch.Tensor) -> torch.Tensor:
        x = force_history.reshape(force_history.shape[0], -1)
        return self.encoder(x)


class ResidualNoPredictionPolicy(nn.Module):
    def __init__(
        self,
        force_encoder: TrainableForceHistoryEncoder,
        other_input_dim: int,
        output_dim: int,
        *,
        force_projection_dim: int = 64,
        shared_hidden_dims: list[int] | None = None,
        delta_head_hidden_dims: list[int] | None = None,
        gate_head_hidden_dims: list[int] | None = None,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.force_encoder = force_encoder
        self.force_projection = nn.Sequential(
            nn.Linear(force_encoder.output_dim, int(force_projection_dim)),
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

    def forward(self, force_history: torch.Tensor, other_input: torch.Tensor) -> dict[str, torch.Tensor]:
        force_feature = self.force_projection(self.force_encoder(force_history))
        shared = self.shared_mlp(torch.cat([force_feature, other_input], dim=-1))
        return {
            "delta": self.delta_output(self.delta_head(shared)),
            "gate_logit": self.gate_output(self.gate_head(shared)),
        }


def build_model(cfg: dict[str, Any], other_input_dim: int, output_dim: int) -> ResidualNoPredictionPolicy:
    force_cfg = cfg.get("force_encoder", {})
    activation = str(cfg.get("shared_mlp", {}).get("activation", "gelu"))
    dropout = float(cfg.get("shared_mlp", {}).get("dropout", 0.0))
    force_encoder = TrainableForceHistoryEncoder(
        input_dim=int(force_cfg.get("input_dim", 360)),
        output_dim=int(force_cfg.get("output_dim", 256)),
        hidden_dims=list(force_cfg.get("hidden_dims", [256, 256])),
        activation=str(force_cfg.get("activation", activation)),
        dropout=float(force_cfg.get("dropout", dropout)),
    )

    return ResidualNoPredictionPolicy(
        force_encoder=force_encoder,
        other_input_dim=other_input_dim,
        output_dim=output_dim,
        force_projection_dim=int(cfg.get("force_projection", {}).get("output_dim", 64)),
        shared_hidden_dims=list(cfg.get("shared_mlp", {}).get("hidden_dims", [256, 256])),
        delta_head_hidden_dims=list(cfg.get("delta_head", {}).get("hidden_dims", [256, 256])),
        gate_head_hidden_dims=list(cfg.get("gate_head", {}).get("hidden_dims", [128, 128])),
        activation=activation,
        dropout=dropout,
    )
