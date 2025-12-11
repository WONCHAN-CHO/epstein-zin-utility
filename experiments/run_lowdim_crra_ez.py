# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 15:27:38 2025

@author: WONCHAN
"""

import os
import sys
import numpy as np
import torch

# 프로젝트 루트 경로 추가
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.config import MarketParams, PreferenceParams, TrainParams
from core.market import LongRunRiskMarket
from core.policies import PortfolioPolicy, ConsumptionPolicy
from core.value_nets import ValueNet
from core.ez_utility import EZUtility
from core.trainer_pgdpo import CRRAPGDPOTrainer, EZPGDPOTrainer


def make_lowdim_configs(preference_type: str):
    d = 1
    m = 1

    market_params = MarketParams(
        d=d,
        m=m,
        r=0.02,
        T=1.0,
        mu0=np.array([0.08], dtype=np.float32),
        sigma0=np.array([0.20], dtype=np.float32),
        kappa_y=0.4,
        y_bar=0.4,
        xi=0.1,
        y0=0.4,
        w0=1.0,
    )
    
    market_params.W_min = 0.05  # 최소 wealth (1% of initial)
    market_params.c_min_ratio = 0.005  # 최소 consumption ratio (0.5% of wealth)

    if preference_type == "CRRA":
        R = 1.5
        psi = 1.0 / R  # psi ≈ 0.667 (EIS = 1/R)
    else:
        # 개선 3: 파라미터 조정
        R = 1.5
        psi = 1.5  # 기존 0.5 → 1.5 (S = 1/psi = 0.667 < 1)
        # 이제 a = 1 - S = 0.333 > 0, b = 1 - R = -0.5

    pref_params = PreferenceParams(
        preference_type=preference_type,
        R=R,
        psi=psi,
        delta=0.03,
    )

    train_params = TrainParams(
        n_iters=5000,
        batch_size=4096,
        n_steps=128,
        lr_actor=1e-4,
        lr_critic=1e-4,
        lr_costate=1e-4,
        alpha_hjb=0.0,
        beta_pmp=0.0,
        seed=42,
        print_every=100,
        eval_every=200,
    )
    
    if preference_type == "EZ":
        train_params.lambda_crra = 0.7
        train_params.lambda_ez = 0.3
        train_params.w_ruin = 2.0  

    return market_params, pref_params, train_params


def build_trainer(market_params, pref_params, train_params, device, trainer_cls):
    state_dim = 1 + market_params.m  # (W, Y)

    market = LongRunRiskMarket(market_params, device=device)

    portfolio_policy = PortfolioPolicy(
        state_dim=state_dim,
        d=market_params.d,
        hidden_sizes=[128, 128],
    ).to(device)

    consumption_policy = ConsumptionPolicy(
        state_dim=state_dim,
        hidden_sizes=[128, 128],
    ).to(device)

    value_net = ValueNet(
        state_dim=state_dim,
        hidden_sizes=[128, 128],
    ).to(device)

    ez_util = EZUtility(pref_params, device=device)

    trainer = trainer_cls(
        market=market,
        portfolio_policy=portfolio_policy,
        consumption_policy=consumption_policy,
        value_net=value_net,
        ez_util=ez_util,
        market_params=market_params,
        pref_params=pref_params,
        train_params=train_params,
        device=device,
    )

    return trainer


def train_crra(device):
    market_params, pref_params, train_params = make_lowdim_configs("CRRA")
    trainer = build_trainer(
        market_params, pref_params, train_params, device, CRRAPGDPOTrainer
    )

    print("=" * 72)
    print("[Low-dim IMPROVED] Start training (CRRA)")
    print(f"Device: {device}")
    print(
        f"Preference: {pref_params.preference_type}, "
        f"R={pref_params.R:.3f}, psi={pref_params.psi:.3f}, delta={pref_params.delta:.3f}"
    )
    print(f"Constraints: W_min={market_params.W_min}, c_min_ratio={market_params.c_min_ratio}")
    print("=" * 72)

    trainer.train()

    eval_stats = trainer.evaluate(num_paths=4096, n_steps=train_params.n_steps)

    print("-" * 72)
    print("[CRRA] Evaluation summary (low-dim)")
    print(f"  J (CRRA objective): {eval_stats.get('J', 0):.6e}")
    print(f"  CRRA-CE:            {eval_stats.get('CE', 0):.6e}")
    print(f"  J_EZ (EZ log U0):   {eval_stats.get('J_EZ', 0):.6e}")
    print(f"  EZ-CE (exp(logU0)): {eval_stats.get('EZ_CE', 0):.6e}")
    print(f"  Ruin penalty:       {eval_stats.get('ruin_penalty', 0):.6e}")
    print(f"  W_mean:             {eval_stats.get('W_mean', 0):.4f}")
    print(f"  W_final_mean:       {eval_stats.get('W_final_mean', 0):.4f}")
    print(f"  W_min:              {eval_stats.get('W_min', 0):.4f}")
    print("-" * 72)

    return trainer, eval_stats, (market_params, pref_params, train_params)


def build_ez_trainer_with_warmstart(crra_trainer, device):
    market_params, pref_params, train_params = make_lowdim_configs("EZ")
    ez_trainer = build_trainer(
        market_params, pref_params, train_params, device, EZPGDPOTrainer
    )

    # ---- CRRA warm-start ----
    ez_trainer.portfolio_policy.load_state_dict(
        crra_trainer.portfolio_policy.state_dict()
    )
    ez_trainer.consumption_policy.load_state_dict(
        crra_trainer.consumption_policy.state_dict()
    )
    ez_trainer.value_net.load_state_dict(
        crra_trainer.value_net.state_dict()
    )

    return ez_trainer, (market_params, pref_params, train_params)


def train_ez_with_debug(ez_trainer, cfg_ez, device):
    market_params, pref_params, train_params = cfg_ez

    print("=" * 72)
    print("[Low-dim IMPROVED] EZ trainer (after CRRA warm-start)")
    print(f"Device: {device}")
    print(
        f"Preference: {pref_params.preference_type}, "
        f"R={pref_params.R:.3f}, psi={pref_params.psi:.3f}, delta={pref_params.delta:.3f}"
    )
    print(f"Constraints: W_min={market_params.W_min}, c_min_ratio={market_params.c_min_ratio}")
    print(f"Mixed objective: lambda_crra={train_params.lambda_crra}, lambda_ez={train_params.lambda_ez}")
    print(f"Ruin penalty weight: w_ruin={train_params.w_ruin}")
    print("=" * 72)

    # ---- EZ objective gradient + clamp vs no-clip 실험 ----
    ez_trainer.debug_ez_gradient(
        n_paths=1024,
        n_steps=train_params.n_steps
    )

    # ---- 실제 EZ 학습 ----
    ez_trainer.train()

    eval_stats = ez_trainer.evaluate(num_paths=4096, n_steps=train_params.n_steps)

    print("-" * 72)
    print("[EZ] Evaluation summary (low-dim, after EZ training)")
    print(f"  J (CRRA objective): {eval_stats.get('J', 0):.6e}")
    print(f"  CRRA-CE:            {eval_stats.get('CE', 0):.6e}")
    print(f"  J_EZ (EZ log U0):   {eval_stats.get('J_EZ', 0):.6e}")
    print(f"  EZ-CE (exp(logU0)): {eval_stats.get('EZ_CE', 0):.6e}")
    print(f"  Ruin penalty:       {eval_stats.get('ruin_penalty', 0):.6e}")
    print(f"  W_mean:             {eval_stats.get('W_mean', 0):.4f}")
    print(f"  W_final_mean:       {eval_stats.get('W_final_mean', 0):.4f}")
    print(f"  W_min:              {eval_stats.get('W_min', 0):.4f}")
    print("-" * 72)

    return eval_stats


def main():
    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    np.random.seed(42)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)


    # 1) CRRA 학습
    crra_trainer, stats_crra, cfg_crra = train_crra(device)

    # 2) CRRA warm-start → EZ trainer 생성
    ez_trainer, cfg_ez = build_ez_trainer_with_warmstart(crra_trainer, device)

    # 3) EZ objective gradient / clamp vs no-clip 체크 + EZ 학습
    stats_ez = train_ez_with_debug(ez_trainer, cfg_ez, device)

    # 4) 최종 비교 요약
    print("\n" + "=" * 72)
    print("[Low-dim IMPROVED] CRRA vs EZ comparison (summary)")
    print("=" * 72)
    
    print("\n[CRRA Policy Results]")
    print(f"  CRRA-CE:            {stats_crra.get('CE', 0):.6e}")
    print(f"  EZ-CE:              {stats_crra.get('EZ_CE', 0):.6e}")
    print(f"  J_EZ (logU0):       {stats_crra.get('J_EZ', 0):.6e}")
    print(f"  W_final_mean:       {stats_crra.get('W_final_mean', 0):.4f}")
    print(f"  Ruin penalty:       {stats_crra.get('ruin_penalty', 0):.6e}")
    
    print("\n[EZ Policy Results]")
    print(f"  CRRA-CE:            {stats_ez.get('CE', 0):.6e}")
    print(f"  EZ-CE:              {stats_ez.get('EZ_CE', 0):.6e}")
    print(f"  J_EZ (logU0):       {stats_ez.get('J_EZ', 0):.6e}")
    print(f"  W_final_mean:       {stats_ez.get('W_final_mean', 0):.4f}")
    print(f"  Ruin penalty:       {stats_ez.get('ruin_penalty', 0):.6e}")
    
    print("\n[Comparison]")
    ce_crra = stats_crra.get('CE', 0)
    ce_ez = stats_ez.get('CE', 0)
    ez_ce_crra = stats_crra.get('EZ_CE', 0)
    ez_ce_ez = stats_ez.get('EZ_CE', 0)
    
    if ce_crra > 0 and ce_ez > 0:
        ce_improvement = (ce_ez / ce_crra - 1) * 100
        print(f"  CRRA-CE improvement: {ce_improvement:+.2f}%")
    
    if ez_ce_crra > 0 and ez_ce_ez > 0:
        ez_ce_improvement = (ez_ce_ez / ez_ce_crra - 1) * 100
        print(f"  EZ-CE improvement:   {ez_ce_improvement:+.2f}%")
    
    print("=" * 72)


if __name__ == "__main__":
    main()