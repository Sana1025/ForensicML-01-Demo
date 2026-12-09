"""Spatial CNN and spatiotemporal CNN recognizers."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .ctc import SYMBOLS

ARCHITECTURES = ("cnn", "bilstm", "temporal")
MODEL_OPTIONS = ("architecture", "channels", "hidden", "layers", "dropout")


class Recognizer(nn.Module):
    def __init__(self, architecture="bilstm", channels=16, hidden=96, layers=2, dropout=0.2):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.temporal = architecture == "temporal"
        if self.temporal:
            self.stem = nn.Conv3d(1, channels, (5, 5, 5), stride=(1, 2, 2), padding=(2, 2, 2))
        else:
            self.stem = nn.Conv2d(1, channels, 5, stride=2, padding=2)
        self.spatial = nn.Sequential(
            nn.GroupNorm(1, channels), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(channels, channels * 2, 3, padding=1), nn.GroupNorm(1, channels * 2),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(channels * 2, channels * 3, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(),
            nn.Linear(channels * 3 * 8, hidden), nn.ReLU(),
        )
        self.recurrent = None
        output = hidden
        if architecture != "cnn":
            self.recurrent = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True,
                                     dropout=dropout if layers > 1 else 0)
            output *= 2
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(output, len(SYMBOLS)))

    def forward(self, frames, lengths):
        batch, time = frames.shape[:2]
        if self.temporal:
            spatial = self.stem(frames.transpose(1, 2)).transpose(1, 2).flatten(0, 1)
        else:
            spatial = self.stem(frames.flatten(0, 1))
        features = self.spatial(spatial).reshape(batch, time, -1)
        if self.recurrent is not None:
            packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
            encoded, _ = self.recurrent(packed)
            features, _ = pad_packed_sequence(encoded, batch_first=True, total_length=time)
        return self.head(features)
