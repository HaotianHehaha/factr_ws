from __future__ import annotations

from typing import Any

import torch
from torch import nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (int(kernel_size) - 1) * int(dilation)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TCNWrenchPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        channels: list[int],
        kernel_size: int = 5,
        dropout: float = 0.05,
    ):
        super().__init__()
        if not channels:
            raise ValueError("TCN channels must not be empty")
        layers: list[nn.Module] = []
        in_channels = int(input_dim)
        for layer_idx, out_channels in enumerate(channels):
            layers.append(
                TemporalBlock(
                    in_channels=in_channels,
                    out_channels=int(out_channels),
                    kernel_size=int(kernel_size),
                    dilation=2**layer_idx,
                    dropout=float(dropout),
                )
            )
            in_channels = int(out_channels)
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(in_channels, int(output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dataset returns [B, H, F]; Conv1d expects [B, F, H].
        x = x.transpose(1, 2)
        features = self.tcn(x)
        last_features = features[:, :, -1]
        return self.head(last_features)


class MLPWindowPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        history: int,
        hidden_dims: list[int],
        dropout: float = 0.0,
    ):
        super().__init__()
        if not hidden_dims:
            raise ValueError("MLP hidden_dims must not be empty")
        dims = [int(input_dim) * int(history), *[int(v) for v in hidden_dims], int(output_dim)]
        layers: list[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-2], dims[1:-1], strict=True):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(start_dim=1))


class LSTMWrenchPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"LSTM hidden_size must be positive, got {hidden_size}")
        if num_layers <= 0:
            raise ValueError(f"LSTM num_layers must be positive, got {num_layers}")
        if head_hidden_dim <= 0:
            raise ValueError(f"LSTM head_hidden_dim must be positive, got {head_hidden_dim}")

        self.lstm = nn.LSTM(
            input_size=int(input_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.Linear(int(hidden_size), int(head_hidden_dim)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(head_hidden_dim), int(output_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_features, _ = self.lstm(x)
        return self.head(sequence_features[:, -1, :])


def build_model(model_cfg: dict[str, Any], *, history: int) -> nn.Module:
    model_type = str(model_cfg.get("type", "tcn")).lower()
    input_dim = int(model_cfg.get("input_dim", 21))
    output_dim = int(model_cfg.get("output_dim", 6))
    if model_type == "tcn":
        return TCNWrenchPredictor(
            input_dim=input_dim,
            output_dim=output_dim,
            channels=[int(v) for v in model_cfg.get("channels", [64, 64, 64, 64])],
            kernel_size=int(model_cfg.get("kernel_size", 5)),
            dropout=float(model_cfg.get("dropout", 0.05)),
        )
    if model_type == "mlp":
        return MLPWindowPredictor(
            input_dim=input_dim,
            output_dim=output_dim,
            history=history,
            hidden_dims=[int(v) for v in model_cfg.get("hidden_dims", [256, 256])],
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
    if model_type == "lstm":
        return LSTMWrenchPredictor(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_size=int(model_cfg.get("hidden_size", 128)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            head_hidden_dim=int(model_cfg.get("head_hidden_dim", 256)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown model.type: {model_type!r}")
