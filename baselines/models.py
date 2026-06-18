import math

import torch
import torch.nn as nn

from models.architectures.mfcann import MFCANN


class MFCANNBaseline(MFCANN):
    """MFCANN-main compatible baseline with the project trainer output contract."""

    def __init__(
        self,
        in_channels,
        out_channels,
        intra_reduction_radio=1,
        inter_reduction_radio=4,
        n_filters=32,
        kernel_sizes=None,
        bottleneck_channels=32,
        activation=None,
        device=None,
    ):
        if kernel_sizes is None:
            kernel_sizes = [9, 19, 39]
        if activation is None:
            activation = nn.ReLU()
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            n_filters=n_filters,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            activation=activation,
            device=device,
        )


class LSTMBaseline(nn.Module):
    """LSTM baseline with the same input/output contract as the project trainer."""

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        bidirectional=False,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        feature_size = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_size),
            nn.Dropout(dropout),
            nn.Linear(feature_size, out_channels),
        )

    def forward(self, x):
        # Project [B, C, L] to the recurrent format [B, L, C].
        seq = x.transpose(1, 2)
        out, _ = self.lstm(seq)
        pooled = out.mean(dim=1)
        logits = self.classifier(pooled)
        feature = out.transpose(1, 2)
        return logits, feature


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerBaseline(nn.Module):
    """Transformer encoder baseline for window-level leak classification."""

    def __init__(
        self,
        in_channels,
        out_channels,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.2,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead.")

        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_channels),
        )

    def forward(self, x):
        seq = x.transpose(1, 2)
        h = self.input_proj(seq)
        h = self.pos_encoder(h)
        out = self.encoder(h)
        pooled = out.mean(dim=1)
        logits = self.classifier(pooled)
        feature = out.transpose(1, 2)
        return logits, feature
