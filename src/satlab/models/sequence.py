"""Small portable Torch models for current-state and trailing-event tensors."""

import torch
from torch import nn


class SequenceModel(nn.Module):
    def __init__(self, architecture, width, window, hidden=32):
        super().__init__()
        self.architecture = architecture
        self.project = nn.Linear(width, hidden)
        if architecture == "mlp":
            self.encoder = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        elif architecture == "lstm":
            self.encoder = nn.LSTM(hidden, hidden, batch_first=True)
        elif architecture == "transformer":
            self.position = nn.Parameter(torch.zeros(window, hidden))
            self.encoder = nn.TransformerEncoderLayer(
                hidden, 4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.0
            )
            self.register_buffer(
                "_causal",
                torch.ones(window, window, dtype=torch.bool).triu(1),
                persistent=False,
            )
        else:
            raise ValueError("Unknown sequence architecture")
        self.output = nn.Linear(hidden, 8)

    def forward(self, features):
        if self.architecture == "mlp":
            encoded = self.encoder(self.project(features[:, -1]))
        else:
            encoded = self.project(features)
            if self.architecture == "lstm":
                encoded = self.encoder(encoded)[0][:, -1]
            else:
                encoded = self.encoder(encoded + self.position, src_mask=self._causal)[
                    :, -1
                ]
        return self.output(encoded)


def restore(state, device="cpu"):
    model = SequenceModel(
        state["architecture"],
        len(state["columns"]) + 1,
        state["window"],
        state["hidden"],
    ).to(device)
    model.load_state_dict(
        {
            key: torch.tensor(value, device=device)
            for key, value in state["weights"].items()
        }
    )
    return model.eval()
