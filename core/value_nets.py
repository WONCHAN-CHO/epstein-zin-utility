# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:50:42 2025

@author: WONCHAN
"""

# core/value_nets.py
import torch
import torch.nn as nn

from .policies import MLP


class ValueNet(nn.Module):
    def __init__(self, state_dim: int, hidden_sizes):
        super().__init__()
        self.mlp = MLP(state_dim, 1, hidden_sizes)

    def forward(self, state):
        return self.mlp(state).squeeze(-1)
