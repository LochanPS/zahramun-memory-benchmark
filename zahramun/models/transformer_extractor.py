"""Transformer-encoder features extractor over a fixed context window.

A GTrXL-flavoured memory model for the Zahramun beacon probe: instead of
concatenating the last k frames (frame-stack) or carrying a recurrent hidden
state (LSTM), it applies multi-head self-attention over a window of the last
``n_stack`` observations, with sinusoidal positional encoding, then mean-pools
the encoded tokens.

It is a *bounded*-memory model: its horizon is the window length ``n_stack``
(set larger than the frame-stack k=4 so it can, in principle, bridge the longer
blackout horizons). It is NOT unbounded attention over a full episode — true
full-history attention is impractical inside SB3's PPO rollout — so the write-up
must describe it as "attention over an n_stack-step context window", not
infinite memory. Its purpose is to answer: at equal (and longer) information
access, does attention beat concatenation (frame-stack) and recurrence (LSTM)?

The class lives in a stable importable module on purpose: SB3 pickles the
features-extractor *class reference* into the saved model, so both train.py and
evaluate.py must be able to import it by this path to load a trained policy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class WindowTransformerExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        n_stack: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        features_dim: int = 128,
    ):
        super().__init__(observation_space, features_dim)
        total = int(np.prod(observation_space.shape))
        if total % n_stack != 0:
            raise ValueError(
                f"obs size {total} not divisible by n_stack {n_stack}; "
                "VecFrameStack n_stack must match the extractor's n_stack")
        self.n_stack = int(n_stack)
        self.base_dim = total // self.n_stack
        self.d_model = int(d_model)

        self.input_proj = nn.Linear(self.base_dim, self.d_model)
        self.register_buffer(
            "pos_enc", self._sinusoid(self.n_stack, self.d_model).unsqueeze(0))
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out = nn.Linear(self.d_model, features_dim)

    @staticmethod
    def _sinusoid(n: int, d: int) -> torch.Tensor:
        pe = torch.zeros(n, d)
        pos = torch.arange(0, n, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32)
                        * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        # VecFrameStack lays frames out oldest -> newest along the flat axis.
        x = obs.view(b, self.n_stack, self.base_dim)
        x = self.input_proj(x) + self.pos_enc
        x = self.encoder(x)              # (b, n_stack, d_model)
        x = x.mean(dim=1)                # order-robust pool; attention already
        return self.out(x)               # routes the informative frame everywhere
