# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:51:34 2025

@author: WONCHAN
"""

# core/trainer_pgdpo.py

import numpy as np
import torch

from core.config import MarketParams, PreferenceParams, TrainParams
from core.ez_utility import EZUtility


class BasePGDPOTrainer:
    def __init__(
        self,
        market,
        portfolio_policy,
        consumption_policy,
        value_net,
        ez_util: EZUtility,
        market_params: MarketParams,
        pref_params: PreferenceParams,
        train_params: TrainParams,
        device: torch.device,
    ):
        self.market = market
        self.portfolio_policy = portfolio_policy
        self.consumption_policy = consumption_policy
        self.value_net = value_net
        self.ez_util = ez_util
        self.mp = market_params
        self.pref = pref_params
        self.tp = train_params
        self.device = device

        params_actor = list(portfolio_policy.parameters()) + list(
            consumption_policy.parameters()
        )
        self.opt_actor = torch.optim.Adam(
            params_actor, lr=train_params.lr_actor
        )
        self.opt_critic = torch.optim.Adam(
            value_net.parameters(), lr=train_params.lr_critic
        )

    def _compute_crra_objective(self, paths):
        delta = self.pref.delta
        R = self.pref.R

        t = paths["t"]
        dt = paths["dt"]
        C = paths["C"]
        W_T = paths["W"][-1, :, 0]

        C_clamp = torch.clamp(C, min=1e-8)
        if abs(R - 1.0) < 1e-8:
            u_c = torch.log(C_clamp)
        else:
            u_c = C_clamp ** (1.0 - R) / (1.0 - R)

        disc = torch.exp(-delta * t[:-1]).view(-1, 1, 1)
        U_flow = (disc * u_c) * dt

        W_clamp = torch.clamp(W_T, min=1e-8)
        if abs(R - 1.0) < 1e-8:
            U_T = torch.log(W_clamp)
        else:
            U_T = W_clamp ** (1.0 - R) / (1.0 - R)

        J = U_flow.sum(dim=0).squeeze(-1) + torch.exp(-delta * t[-1]) * U_T
        return J.mean()

    def _compute_ez_objective_log(self, paths):
        R = float(self.pref.R)
        psi = float(self.pref.psi)
        delta = float(self.pref.delta)

        S = 1.0 / psi
        dt = paths["dt"]
        beta = float(torch.exp(torch.tensor(-delta * dt, device=self.device)))

        C = paths["C"].squeeze(-1)
        W_T = paths["W"][-1, :, 0]

        eps = 1e-8
        maxv = 1e8
        log_eps = -50.0
        log_max = 50.0

        W_clamp = torch.clamp(W_T, min=eps, max=maxv)
        if abs(R - 1.0) < 1e-8:
            U_T = torch.log(W_clamp)
        else:
            U_T = W_clamp ** (1.0 - R)
        U_T = torch.clamp(U_T, min=eps, max=maxv)
        logU_next = torch.log(U_T)
        logU_next = torch.clamp(logU_next, min=log_eps, max=log_max)

        a = 1.0 - S
        b = 1.0 - R
        n_steps = C.shape[0]

        beta_t = torch.tensor(beta, device=self.device)
        one_minus_beta_t = torch.tensor(1.0 - beta, device=self.device)

        for k in reversed(range(n_steps)):
            c_k = torch.clamp(C[k], min=eps, max=maxv)
            log_c = torch.log(c_k)

            if abs(a) < 1e-8:
                log_c_a = log_c
            else:
                log_c_a = a * log_c
            log_c_a = torch.clamp(log_c_a, min=log_eps, max=log_max)

            logU_next = torch.clamp(logU_next, min=log_eps, max=log_max)

            if abs(b) < 1e-8:
                logE_Ub = torch.mean(logU_next)
            else:
                z = b * logU_next
                z_max = torch.max(z)
                logE_Ub = z_max + torch.log(torch.mean(torch.exp(z - z_max)))
            logE_Ub = torch.clamp(logE_Ub, min=log_eps, max=log_max)

            if abs(b) < 1e-8:
                log_cont_term = logE_Ub
            else:
                log_cont_term = (a / b) * logE_Ub
            log_cont_term = torch.clamp(log_cont_term, min=log_eps, max=log_max)

            term1_log = torch.log(one_minus_beta_t) + log_c_a
            term2_log = torch.log(beta_t) + log_cont_term

            m = torch.max(term1_log, term2_log)
            log_inner = m + torch.log(
                torch.exp(term1_log - m) + torch.exp(term2_log - m)
            )
            log_inner = torch.clamp(log_inner, min=log_eps, max=log_max)

            if abs(a) < 1e-8:
                logU_k = log_inner
            else:
                logU_k = (1.0 / a) * log_inner
            logU_k = torch.clamp(logU_k, min=log_eps, max=log_max)

            logU_next = logU_k

        logU0 = torch.mean(logU_next)
        logU0 = torch.clamp(logU0, min=log_eps, max=log_max)
        return logU0

    def _compute_ez_objective_log_noclip(self, paths):
        R = float(self.pref.R)
        psi = float(self.pref.psi)
        delta = float(self.pref.delta)

        S = 1.0 / psi
        dt = paths["dt"]
        beta = float(torch.exp(torch.tensor(-delta * dt, device=self.device)))

        C = paths["C"].squeeze(-1)
        W_T = paths["W"][-1, :, 0]

        eps = 1e-8
        maxv = 1e8

        W_clamp = torch.clamp(W_T, min=eps, max=maxv)
        if abs(R - 1.0) < 1e-8:
            U_T = torch.log(W_clamp)
        else:
            U_T = W_clamp ** (1.0 - R)
        U_T = torch.clamp(U_T, min=eps, max=maxv)
        logU_next = torch.log(U_T)

        a = 1.0 - S
        b = 1.0 - R
        n_steps = C.shape[0]

        beta_t = torch.tensor(beta, device=self.device)
        one_minus_beta_t = torch.tensor(1.0 - beta, device=self.device)

        for k in reversed(range(n_steps)):
            c_k = torch.clamp(C[k], min=eps, max=maxv)
            log_c = torch.log(c_k)

            if abs(a) < 1e-8:
                log_c_a = log_c
            else:
                log_c_a = a * log_c

            if abs(b) < 1e-8:
                logE_Ub = torch.mean(logU_next)
            else:
                z = b * logU_next
                z_max = torch.max(z)
                logE_Ub = z_max + torch.log(torch.mean(torch.exp(z - z_max)))

            if abs(b) < 1e-8:
                log_cont_term = logE_Ub
            else:
                log_cont_term = (a / b) * logE_Ub

            term1_log = torch.log(one_minus_beta_t) + log_c_a
            term2_log = torch.log(beta_t) + log_cont_term

            m = torch.max(term1_log, term2_log)
            log_inner = m + torch.log(
                torch.exp(term1_log - m) + torch.exp(term2_log - m)
            )

            if abs(a) < 1e-8:
                logU_k = log_inner
            else:
                logU_k = (1.0 / a) * log_inner

            logU_next = logU_k

        logU0 = torch.mean(logU_next)
        return logU0

    def _compute_ruin_penalty(self, paths):
        """
        강화된 ruin penalty:
        1. Wealth가 최소값 이하로 떨어지는 경우
        2. Consumption이 wealth floor 이하로 떨어지는 경우
        """
        W = paths["W"]  # (n_steps+1, n_paths, 1)
        C = paths["C"]  # (n_steps, n_paths, 1)
        
        W_min = getattr(self.mp, "W_min", 1e-3)
        
        # Wealth ruin penalty
        shortfall_W = torch.relu(W_min - W)
        penalty_W = shortfall_W.mean()
        
        # Consumption floor penalty (C < c_min * W)
        c_min_ratio = getattr(self.mp, "c_min_ratio", 0.01)
        W_current = W[:-1]  # (n_steps, n_paths, 1)
        C_floor = c_min_ratio * W_current
        shortfall_C = torch.relu(C_floor - C)
        penalty_C = shortfall_C.mean()
        
        # Wealth가 너무 낮아지는 경우 추가 페널티
        low_wealth_threshold = 0.1 * self.mp.w0
        low_wealth_penalty = torch.relu(low_wealth_threshold - W).mean()
        
        total_penalty = penalty_W + penalty_C + 2.0 * low_wealth_penalty
        
        return total_penalty

    def compute_objective(self, paths):
        raise NotImplementedError

    def _compute_losses(self, paths):
        J = self.compute_objective(paths)
        L_pg = -J

        L_hjb = torch.tensor(0.0, device=self.device)
        L_pmp = torch.tensor(0.0, device=self.device)

        L_total = L_pg + self.tp.alpha_hjb * L_hjb + self.tp.beta_pmp * L_pmp

        loss_dict = {
            "L_pg": float(L_pg.detach().item()),
            "L_hjb": float(L_hjb.detach().item()),
            "L_pmp": float(L_pmp.detach().item()),
            "J": float(J.detach().item()),
        }
        return L_total, loss_dict

    def train(self):
        torch.manual_seed(self.tp.seed)
        np.random.seed(self.tp.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.tp.seed)

        for it in range(1, self.tp.n_iters + 1):
            self.opt_actor.zero_grad()
            self.opt_critic.zero_grad()

            paths = self.market.simulate_paths(
                n_paths=self.tp.batch_size,
                n_steps=self.tp.n_steps,
                portfolio_policy=self.portfolio_policy,
                consumption_policy=self.consumption_policy,
            )

            L_total, loss_dict = self._compute_losses(paths)
            L_total.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.portfolio_policy.parameters())
                + list(self.consumption_policy.parameters()),
                max_norm=1.0,
            )
            self.opt_actor.step()
            self.opt_critic.step()

            if it % self.tp.print_every == 0 or it == 1:
                print(
                    f"[{it:05d}] "
                    f"L_pg={loss_dict['L_pg']:.4e} "
                    f"J={loss_dict['J']:.4e}"
                )

    @torch.no_grad()
    def evaluate(self, num_paths: int, n_steps: int):
        paths = self.market.simulate_paths(
            n_paths=num_paths,
            n_steps=n_steps,
            portfolio_policy=self.portfolio_policy,
            consumption_policy=self.consumption_policy,
        )

        J_crra = self._compute_crra_objective(paths)
        R = self.pref.R
        if abs(R - 1.0) < 1e-8:
            ce_crra = torch.exp(J_crra)
        else:
            ce_crra = torch.clamp((1.0 - R) * J_crra, min=1e-12) ** (
                1.0 / (1.0 - R)
            )

        J_ez = None
        ez_ce = None
        if self.ez_util is not None:
            logU0 = self._compute_ez_objective_log_noclip(paths)
            J_ez = float(logU0.item())
            ez_ce = float(torch.exp(logU0).item())

        ruin_pen = self._compute_ruin_penalty(paths)
        ruin_pen_val = float(ruin_pen.item())
        
        # 추가 통계
        W = paths["W"]
        W_mean = float(W.mean().item())
        W_std = float(W.std().item())
        W_min = float(W.min().item())
        W_final_mean = float(W[-1].mean().item())

        stats = {
            "J": float(J_crra.item()),
            "CE": float(ce_crra.item()),
            "J_EZ": J_ez,
            "EZ_CE": ez_ce,
            "ruin_penalty": ruin_pen_val,
            "W_mean": W_mean,
            "W_std": W_std,
            "W_min": W_min,
            "W_final_mean": W_final_mean,
        }
        return stats

    def _actor_grad_norm(self):
        total = 0.0
        for p in list(self.portfolio_policy.parameters()) + list(
            self.consumption_policy.parameters()
        ):
            if p.grad is None:
                continue
            param_norm = p.grad.data.norm(2)
            total += param_norm.item() ** 2
        return float(total ** 0.5)


class CRRAPGDPOTrainer(BasePGDPOTrainer):
    def compute_objective(self, paths):
        return self._compute_crra_objective(paths)


class EZPGDPOTrainer(BasePGDPOTrainer):
    def compute_objective(self, paths):
        J_crra = self._compute_crra_objective(paths)
        J_ez = self._compute_ez_objective_log_noclip(paths)
        ruin_pen = self._compute_ruin_penalty(paths)

        lambda_crra = getattr(self.tp, "lambda_crra", 0.0)
        lambda_ez = getattr(self.tp, "lambda_ez", 1.0)
        w_ruin = getattr(self.tp, "w_ruin", 0.0)

        J_total = lambda_crra * J_crra + lambda_ez * J_ez - w_ruin * ruin_pen

        self._last_J_crra = float(J_crra.detach().item())
        self._last_J_ez = float(J_ez.detach().item())
        self._last_ruin = float(ruin_pen.detach().item())
        self._last_J_total = float(J_total.detach().item())

        return J_total

    def _compute_losses(self, paths):
        J_crra = self._compute_crra_objective(paths)
        J_ez = self._compute_ez_objective_log_noclip(paths)
        ruin_pen = self._compute_ruin_penalty(paths)

        lambda_crra = getattr(self.tp, "lambda_crra", 0.0)
        lambda_ez = getattr(self.tp, "lambda_ez", 1.0)
        w_ruin = getattr(self.tp, "w_ruin", 0.0)

        J_total = lambda_crra * J_crra + lambda_ez * J_ez - w_ruin * ruin_pen

        L_pg = -J_total
        L_hjb = torch.tensor(0.0, device=self.device)
        L_pmp = torch.tensor(0.0, device=self.device)

        L_total = L_pg + self.tp.alpha_hjb * L_hjb + self.tp.beta_pmp * L_pmp

        loss_dict = {
            "L_pg": float(L_pg.detach().item()),
            "L_hjb": float(L_hjb.detach().item()),
            "L_pmp": float(L_pmp.detach().item()),
            "J": float(J_total.detach().item()),
            "J_crra": float(J_crra.detach().item()),
            "J_ez": float(J_ez.detach().item()),
            "ruin_penalty": float(ruin_pen.detach().item()),
        }
        return L_total, loss_dict

    def debug_ez_gradient(self, n_paths: int, n_steps: int):
        print("-" * 72)
        print("[EZ Debug] Checking EZ objective gradients (clamp vs no-clip)")

        self.opt_actor.zero_grad()
        self.opt_critic.zero_grad()
        paths = self.market.simulate_paths(
            n_paths=n_paths,
            n_steps=n_steps,
            portfolio_policy=self.portfolio_policy,
            consumption_policy=self.consumption_policy,
        )

        J_clamp = self._compute_ez_objective_log(paths)
        print(f"[EZ Debug] J_ez (clamped log U0): {J_clamp.item():.6e}")
        J_clamp.backward(retain_graph=True)
        gn_clamp = self._actor_grad_norm()
        print(f"[EZ Debug] grad norm (clamped):  {gn_clamp:.6e}")
        self.opt_actor.zero_grad()
        self.opt_critic.zero_grad()

        J_nc = self._compute_ez_objective_log_noclip(paths)
        print(f"[EZ Debug] J_ez (NO-CLIP log U0): {J_nc.item():.6e}")
        J_nc.backward()
        gn_nc = self._actor_grad_norm()
        print(f"[EZ Debug] grad norm (no-clip):  {gn_nc:.6e}")
        self.opt_actor.zero_grad()
        self.opt_critic.zero_grad()

        print("[EZ Debug] Done.")
        print("-" * 72)


PGDPOTrainer = CRRAPGDPOTrainer