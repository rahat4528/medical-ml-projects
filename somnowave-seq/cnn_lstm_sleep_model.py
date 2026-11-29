"""CNN epoch encoder and bidirectional LSTM sequence model for sleep staging."""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNEpochEncoder(nn.Module):
    """2D CNN turning a single epoch spectrogram `[B, C, F, T]` into an embedding."""

    def __init__(self, in_channels: int = 2, embed_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x).flatten(1)
        return self.drop(out)


class CNNOnlySleepClassifier(nn.Module):
    """Epoch-level CNN classifier used for pretraining and CNN-only ablation."""

    def __init__(self, encoder: CNNEpochEncoder, num_classes: int = 4, embed_dim: int = 64) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


class CNNLSTMSleepModel(nn.Module):
    """Sequence sleep staging model: CNN epoch encoder + BiLSTM over `L` consecutive epochs."""

    def __init__(
        self,
        encoder: CNNEpochEncoder,
        num_classes: int = 4,
        embed_dim: int = 64,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass on `[batch, L, C, F, T]` returning `[batch, L, num_classes]`."""
        b, seq_len, c, freq, t_steps = x_seq.shape
        flat = x_seq.view(b * seq_len, c, freq, t_steps)
        embeds = self.encoder(flat).view(b, seq_len, -1)
        seq_out, _ = self.lstm(embeds)
        return self.head(seq_out)
