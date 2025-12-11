# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:50:02 2025

@author: WONCHAN
"""

# core/market.py
import torch
import numpy as np

from .config import MarketParams


class LongRunRiskMarket:
    def __init__(self, market_params: MarketParams, device: torch.device):
        self.mp = market_params
        self.device = device

        self.d = market_params.d
        self.m = market_params.m
        self.r = market_params.r
        self.T = market_params.T

        self.mu0 = torch.as_tensor(
            market_params.mu0, dtype=torch.float32, device=device
        ).view(1, self.d)
        self.sigma0 = torch.as_tensor(
            market_params.sigma0, dtype=torch.float32, device=device
        ).view(1, self.d)

        self.kappa_y = market_params.kappa_y
        self.y_bar = market_params.y_bar
        self.xi = market_params.xi

        self.y0 = market_params.y0
        self.w0 = market_params.w0

    def simulate_paths(
        self,
        n_paths: int,
        n_steps: int,
        portfolio_policy,
        consumption_policy,
    ):
        device = self.device
        T = self.T
        dt = T / n_steps

        t_grid = torch.linspace(0.0, T, n_steps + 1, device=device)

        W = torch.full((n_paths,), self.w0, dtype=torch.float32, device=device)
        Y = torch.full((n_paths,), self.y0, dtype=torch.float32, device=device)

        W_hist = torch.zeros(n_steps + 1, n_paths, 1, device=device)
        Y_hist = torch.zeros(n_steps + 1, n_paths, 1, device=device)
        C_hist = torch.zeros(n_steps, n_paths, 1, device=device)
        Pi_hist = torch.zeros(n_steps, n_paths, self.d, device=device)

        W_hist[0, :, 0] = W
        Y_hist[0, :, 0] = Y

        for k in range(n_steps):
            t = t_grid[k]
            state = torch.stack([W, Y], dim=-1)  # (N, 2)

            pi = portfolio_policy(state)  # (N, d)
            c = consumption_policy(state)  # (N, 1)

            C_hist[k] = c
            Pi_hist[k] = pi

            mu = self.mu0.expand(n_paths, -1)
            sigma = self.sigma0.expand(n_paths, -1)

            dW_bm = torch.randn(n_paths, self.d, device=device) * np.sqrt(dt)
            dZ_bm = torch.randn(n_paths, 1, device=device) * np.sqrt(dt)

            drift_W = self.r * W + torch.sum(pi * mu, dim=-1) - c.squeeze(-1)
            diff_W = torch.sum(pi * sigma * dW_bm, dim=-1)

            W = W + drift_W * dt + diff_W

            kappa = self.kappa_y
            y_bar = self.y_bar
            xi = self.xi

            dY = kappa * (y_bar - Y) * dt + xi * dZ_bm.squeeze(-1)
            Y = Y + dY

            W_hist[k + 1, :, 0] = W
            Y_hist[k + 1, :, 0] = Y

        paths = {
            "t": t_grid,
            "W": W_hist,
            "Y": Y_hist,
            "C": C_hist,
            "Pi": Pi_hist,
            "dt": dt,
        }
        return paths
