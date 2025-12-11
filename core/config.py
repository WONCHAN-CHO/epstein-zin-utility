# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:49:23 2025

@author: WONCHAN
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class MarketParams:
    d: int        # number of risky assets
    m: int        # number of factors
    r: float      # risk-free rate
    T: float      # horizon
    mu0: np.ndarray   # (d,)
    sigma0: np.ndarray  # (d,)
    kappa_y: float
    y_bar: float
    xi: float
    y0: float
    w0: float


@dataclass
class PreferenceParams:
    preference_type: str  # "CRRA" or "EZ"
    R: float
    psi: float
    delta: float


@dataclass
class TrainParams:
    n_iters: int
    batch_size: int
    n_steps: int
    lr_actor: float
    lr_critic: float
    lr_costate: float
    alpha_hjb: float
    beta_pmp: float
    seed: int
    print_every: int
    eval_every: int
