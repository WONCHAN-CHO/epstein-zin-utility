# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:50:23 2025

@author: WONCHAN
"""

# core/policies.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_sizes):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PortfolioPolicy(nn.Module):
    def __init__(self, state_dim: int, d: int, hidden_sizes):
        super().__init__()
        self.d = d
        self.mlp = MLP(state_dim, d, hidden_sizes)

    def forward(self, state):
        out = self.mlp(state)
        return torch.tanh(out)  # e.g. leverage bounded in [-1, 1]


class ConsumptionPolicy(nn.Module):
    def __init__(self, state_dim: int, hidden_sizes):
        super().__init__()
        self.mlp = MLP(state_dim, 1, hidden_sizes)

    def forward(self, state):
        x = self.mlp(state)
        c = F.softplus(x)
        return c
