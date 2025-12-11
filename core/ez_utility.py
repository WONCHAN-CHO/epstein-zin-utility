# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:51:10 2025

@author: WONCHAN
"""

# core/ez_utility.py
import torch

from .config import PreferenceParams


class EZUtility:
    """
    Epstein–Zin stochastic differential utility helper.

    Parameters
    ----------
    pref : PreferenceParams
        R (risk aversion), psi (EIS), delta (discount rate)
    device : torch.device
    """

    def __init__(self, pref: PreferenceParams, device: torch.device):
        self.pref = pref
        self.device = device

        R = pref.R
        psi = pref.psi
        self.R = float(R)
        self.psi = float(psi)
        self.delta = float(pref.delta)

        # S = 1/psi,  ρ = (S-R)/(1-R),  ν = (1-R)/(1-S)
        self.S = 1.0 / self.psi
        if abs(1.0 - self.R) > 1e-8:
            self.rho = (self.S - self.R) / (1.0 - self.R)
        else:
            # R → 1 일 때는 ρ → 0 (CRRA limit)
            self.rho = 0.0

        if abs(1.0 - self.S) > 1e-8:
            self.nu = (1.0 - self.R) / (1.0 - self.S)
        else:
            # S → 1 (log-EIS limit)
            self.nu = 1.0

    # ---------- 기본 CRRA 유틸리티 ----------

    def crra_u(self, c: torch.Tensor) -> torch.Tensor:
        R = self.R
        c_clamped = torch.clamp(c, min=1e-8)
        if abs(R - 1.0) < 1e-8:
            return torch.log(c_clamped)
        return c_clamped ** (1.0 - R) / (1.0 - R)

    # ---------- EZ aggregator (difference form) ----------

    def aggregator(self, c: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        EZ difference-form aggregator f(c, V).

        논문에서 쓰는 형태 (예: g^Δ_EZ):

          f(c, v)
            = c^{1-S} / (1-S) * ((1-R)v)^ρ  -  δ * ν * v

        - S = 1/psi, ρ = (S-R)/(1-R), ν = (1-R)/(1-S).
        - S = R 일 때는 CRRA limit:
              f(c, v) = u(c) - δ v.
        """

        R = self.R
        S = self.S
        rho = self.rho
        nu = self.nu
        delta = self.delta

        c = c.view(-1) if c.dim() > 1 and c.size(-1) == 1 else c
        V = V.view(-1) if V.dim() > 1 and V.size(-1) == 1 else V

        c_clamped = torch.clamp(c, min=1e-8)
        v_clamped = torch.clamp(V, min=1e-8)

        # CRRA limit (S = R) → additive utility
        if abs(S - R) < 1e-8:
            u_c = self.crra_u(c_clamped)
            return u_c - delta * v_clamped

        # 일반 EZ case
        # term1 = c^{1-S} / (1-S)
        term1 = c_clamped ** (1.0 - S) / (1.0 - S)

        # term2 = ((1-R)v)^ρ
        if abs(rho) < 1e-8:
            term2 = torch.ones_like(v_clamped)
        else:
            term2 = torch.clamp((1.0 - R) * v_clamped, min=1e-8) ** rho

        f = term1 * term2 - delta * nu * v_clamped
        return f

    def d_aggregator_dc(self, c: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """
        ∂f/∂c 에 해당하는 항.

        f(c,v) = c^{1-S} / (1-S) * ((1-R)v)^ρ - δ ν v  이므로

          ∂f/∂c = c^{-S} * ((1-R)v)^ρ

        - S = R 인 경우에는 CRRA limit:
          f(c,v) = u(c) - δ v,  ∂f/∂c = u'(c).
        """

        R = self.R
        S = self.S
        rho = self.rho

        c = c.view(-1) if c.dim() > 1 and c.size(-1) == 1 else c
        V = V.view(-1) if V.dim() > 1 and V.size(-1) == 1 else V

        c_clamped = torch.clamp(c, min=1e-8)
        v_clamped = torch.clamp(V, min=1e-8)

        # CRRA limit
        if abs(S - R) < 1e-8:
            R = self.R
            if abs(R - 1.0) < 1e-8:
                return 1.0 / c_clamped
            return c_clamped ** (-R)

        # 일반 EZ case
        if abs(rho) < 1e-8:
            term2 = torch.ones_like(v_clamped)
        else:
            term2 = torch.clamp((1.0 - R) * v_clamped, min=1e-8) ** rho

        df_dc = c_clamped ** (-S) * term2
        return df_dc

    # ---------- CE 계산 (현재는 CRRA 해석 기반) ----------

    def compute_crra_ce_from_terminal(self, W_T: torch.Tensor) -> torch.Tensor:
        """
        단순 CRRA 관점에서 terminal wealth 기반 certainty equivalent.
        """
        R = self.R
        W_Tc = torch.clamp(W_T, min=1e-8)

        if abs(R - 1.0) < 1e-8:
            m_log = torch.mean(torch.log(W_Tc))
            return torch.exp(m_log)

        U = W_Tc ** (1.0 - R) / (1.0 - R)
        J = torch.mean(U)
        CE = torch.clamp((1.0 - R) * J, min=1e-12) ** (1.0 / (1.0 - R))
        return CE

    def compute_ez_like_ce(self, V_0: torch.Tensor) -> torch.Tensor:
        """
        EZ-CE 자리.

        현재는 V_0를 'effective CRRA 가치'로 보고
          CE_EZ ≈ ((1-R) V_0)^{1/(1-R)}
        로 정의.
        나중에 진짜 EZ-CE 공식을 쓰고 싶으면 이 부분만 교체하면 됨.
        """
        R = self.R
        V0c = torch.clamp(V_0, min=1e-8)

        if abs(R - 1.0) < 1e-8:
            return torch.exp(V0c)

        ce = torch.clamp((1.0 - R) * V0c, min=1e-12) ** (1.0 / (1.0 - R))
        return ce
