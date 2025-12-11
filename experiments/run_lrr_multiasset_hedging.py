# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 14:14:35 2025

@author: WONCHAN
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 프로젝트 루트 경로 추가
# ---------------------------------------------------------------------
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)          # epstein zin utility function/
CORE_DIR = os.path.join(PROJECT_ROOT, "core")     # epstein zin utility function/core

if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.config import MarketParams, PreferenceParams, TrainParams
from core.market import LongRunRiskMarket
from core.policies import PortfolioPolicy, ConsumptionPolicy
from core.value_nets import ValueNet
from core.ez_utility import EZUtility
from core.trainer_pgdpo import CRRAPGDPOTrainer

CANDIDATES = [
    os.path.dirname(os.path.abspath(__file__)),  # experiments
    PROJECT_ROOT,                                # project root
]
for p in CANDIDATES:
    if p not in sys.path:
        sys.path.insert(0, p)

from core.comprehensive_hedging_analysis import (
    comprehensive_hedging_analysis,
    plot_all_assets_hedging,
    plot_characteristics_analysis,
    generate_economic_interpretation_report,
)

from hedging_mc_robustness import (
    run_monte_carlo_pathwise_experiment,
    run_robustness_experiments,
    compute_pgdpo_hedging_decomposition,
)

# ---------------------------------------------------------------------
# 1. Multi-asset LRR 설정 생성
# ---------------------------------------------------------------------
def make_lrr_multi_configs(
    d: int = 5,
    preference_type: str = "CRRA",
):
    m = 1

    r = 0.02
    T = 1.0

    mu0 = np.linspace(0.06, 0.14, d).astype(np.float32)
    sigma0 = np.linspace(0.15, 0.30, d).astype(np.float32)

    kappa_y = 0.4
    y_bar = 0.4
    xi = 0.1
    y0 = 0.4

    market_params = MarketParams(
        d=d,
        m=m,
        r=r,
        T=T,
        mu0=mu0,
        sigma0=sigma0,
        kappa_y=kappa_y,
        y_bar=y_bar,
        xi=xi,
        y0=y0,
        w0=1.0,
    )

    market_params.W_min = 0.05
    market_params.W_max = 0.70
    market_params.y_min = 0.10
    market_params.y_max = 0.70
    market_params.leverage_max = 2.0
    market_params.c_ratio_max = 0.25

    # LRR factor loading (자산별 장기위험 감도)
    lambda_y = np.full(d, 0.10, dtype=np.float32)
    market_params.lambda_y = lambda_y

    if preference_type.upper() == "CRRA":
        R = 1.5
        psi = 1.0 / R
    else:
        R = 1.5
        psi = 1.0 / R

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
        eval_every=500,
    )

    market_params.W_min = 0.05
    market_params.c_min_ratio = 0.005

    return market_params, pref_params, train_params


# ---------------------------------------------------------------------
# 2. Trainer 빌드
# ---------------------------------------------------------------------
def build_lrr_trainer(
    market_params: MarketParams,
    pref_params: PreferenceParams,
    train_params: TrainParams,
    device: torch.device,
):
    state_dim = 2  # (W, Y)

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

    trainer = CRRAPGDPOTrainer(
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


# ---------------------------------------------------------------------
# 3. Analytic Myopic Policy (multi-asset LRR)
# ---------------------------------------------------------------------
def analytic_myopic_pi(
    states: torch.Tensor,
    market_params: MarketParams,
    pref_params: PreferenceParams,
    device: torch.device,
) -> torch.Tensor:

    R = float(pref_params.R)
    r = float(market_params.r)

    Y = states[:, 1:2]  # (N, 1)

    mu0 = torch.as_tensor(
        market_params.mu0, dtype=torch.float32, device=device
    ).view(1, -1)
    sigma0 = torch.as_tensor(
        market_params.sigma0, dtype=torch.float32, device=device
    ).view(1, -1)

    lambda_y_np = getattr(market_params, "lambda_y", None)
    if lambda_y_np is None:
        lambda_y_np = np.zeros_like(market_params.mu0, dtype=np.float32)
    lambda_y = torch.as_tensor(
        lambda_y_np, dtype=torch.float32, device=device
    ).view(1, -1)

    y_bar = float(market_params.y_bar)

    Y_centered = (Y - y_bar)  # (N, 1)
    mu_Y = mu0 + lambda_y * Y_centered  # (N, d) broadcasting

    excess = mu_Y - r  # (N, d)

    inv_cov_diag = 1.0 / (sigma0 ** 2 + 1e-8)  # (1, d)

    pi_myo = (1.0 / R) * excess * inv_cov_diag  # (N, d)
    return pi_myo


# ---------------------------------------------------------------------
# 4. Hedging surface (PG-DPO full vs analytic myopic)
# ---------------------------------------------------------------------
@torch.no_grad()
def analyze_hedging_surface(
    trainer_full: CRRAPGDPOTrainer,
    market_params: MarketParams,
    pref_params: PreferenceParams,
    device: torch.device,
    n_W: int = 25,
    n_Y: int = 25,
):
    W_min = getattr(market_params, "W_min", 0.05)
    W_max = getattr(market_params, "W_max", 0.70)
    y_min = getattr(market_params, "y_min", 0.10)
    y_max = getattr(market_params, "y_max", 0.70)

    W_grid = torch.linspace(W_min, W_max, n_W, device=device)
    Y_grid = torch.linspace(y_min, y_max, n_Y, device=device)

    WW, YY = torch.meshgrid(W_grid, Y_grid, indexing="ij")  # (n_W, n_Y)
    states = torch.stack([WW.reshape(-1), YY.reshape(-1)], dim=-1)  # (N, 2)

    pi_full = trainer_full.portfolio_policy(states)
    pi_full = pi_full.reshape(n_W, n_Y, market_params.d)

    pi_myopic = analytic_myopic_pi(
        states, market_params, pref_params, device
    )
    pi_myopic = pi_myopic.reshape(n_W, n_Y, market_params.d)

    pi_hedge = pi_full - pi_myopic

    mean_abs_hedge_per_asset = pi_hedge.abs().mean(dim=(0, 1))
    total_mean_abs_hedge = float(pi_hedge.abs().mean().item())

    print("=" * 72)
    print("[Hedging Demand] Multi-asset LRR (CRRA, PG-DPO vs analytic myopic)")
    print(f"  d (assets) = {market_params.d},  m (factors) = {market_params.m}")
    print(f"  W ∈ [{W_min:.3f}, {W_max:.3f}],  Y ∈ [{y_min:.3f}, {y_max:.3f}]")
    print("-" * 72)
    print("Average per asset |pi_full - pi_myo^theory|:")
    for j in range(market_params.d):
        print(
            f"  Asset {j+1:2d}: "
            f"{float(mean_abs_hedge_per_asset[j].detach().cpu().item()):.6e}"
        )
    print("-" * 72)
    print(f"Overall average |pi_hedge|: {total_mean_abs_hedge:.6e}")
    print("=" * 72)

    results = {
        "W_grid": W_grid.detach().cpu().numpy(),
        "Y_grid": Y_grid.detach().cpu().numpy(),
        "pi_full": pi_full.detach().cpu().numpy(),
        "pi_myopic": pi_myopic.detach().cpu().numpy(),
        "pi_hedge": pi_hedge.detach().cpu().numpy(),
    }
    return results


# ---------------------------------------------------------------------
# 5. 단일 자산(예: asset 1)만 간단히 보는 contour plot (옵션)
# ---------------------------------------------------------------------
def plot_hedging_surface(
    results: dict,
    asset_index: int = 0,
    save_prefix: str = None,
):
    W_grid = results["W_grid"]
    Y_grid = results["Y_grid"]

    pi_full = results["pi_full"]
    pi_myopic = results["pi_myopic"]
    pi_hedge = results["pi_hedge"]

    Z_full = pi_full[:, :, asset_index]
    Z_myo = pi_myopic[:, :, asset_index]
    Z_hedge = pi_hedge[:, :, asset_index]

    Wm, Ym = np.meshgrid(W_grid, Y_grid, indexing="ij")

    fig1, ax1 = plt.subplots(figsize=(6, 4))
    cf1 = ax1.contourf(Ym, Wm, Z_full, levels=50, cmap="jet")
    plt.colorbar(cf1, ax=ax1)
    ax1.set_xlabel("Y (LRR state)")
    ax1.set_ylabel("W (wealth)")
    ax1.set_title(f"Full policy π_full, asset {asset_index+1}")
    plt.tight_layout()
    if save_prefix is not None:
        fig1.savefig(f"{save_prefix}_full_asset{asset_index+1}.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    cf2 = ax2.contourf(Ym, Wm, Z_myo, levels=50, cmap="jet")
    plt.colorbar(cf2, ax=ax2)
    ax2.set_xlabel("Y (LRR state)")
    ax2.set_ylabel("W (wealth)")
    ax2.set_title(f"Myopic policy π_myo^theory, asset {asset_index+1}")
    plt.tight_layout()
    if save_prefix is not None:
        fig2.savefig(f"{save_prefix}_myopic_asset{asset_index+1}.png", dpi=150)

    fig3, ax3 = plt.subplots(figsize=(6, 4))
    cf3 = ax3.contourf(Ym, Wm, Z_hedge, levels=50, cmap="jet")
    plt.colorbar(cf3, ax=ax3)
    ax3.set_xlabel("Y (LRR state)")
    ax3.set_ylabel("W (wealth)")
    ax3.set_title(
        f"Hedging demand π_full - π_myo^theory, asset {asset_index+1}"
    )
    plt.tight_layout()
    if save_prefix is not None:
        fig3.savefig(f"{save_prefix}_hedge_asset{asset_index+1}.png", dpi=150)

    plt.show()


# ---------------------------------------------------------------------
# 6. 종합 헤징 분석 래퍼
# ---------------------------------------------------------------------
def run_comprehensive_hedging_analysis(
    results: dict,
    market_params: MarketParams,
    paths=None,
    save_dir: str = "./hedging_analysis",
):
    os.makedirs(save_dir, exist_ok=True)

    W_grid = results["W_grid"]
    Y_grid = results["Y_grid"]
    pi_full = results["pi_full"]
    pi_myo = results["pi_myopic"]

    df_chars, analysis_dict = comprehensive_hedging_analysis(
        pi_full=pi_full,
        pi_myo=pi_myo,
        W_grid=W_grid,
        Y_grid=Y_grid,
        market_params=market_params,
        paths=paths,
        save_dir=save_dir,
    )

    plot_all_assets_hedging(
        pi_full=pi_full,
        pi_myo=pi_myo,
        W_grid=W_grid,
        Y_grid=Y_grid,
        market_params=market_params,
        save_dir=save_dir,
    )

    plot_characteristics_analysis(
        df_characteristics=df_chars,
        analysis_dict=analysis_dict,
        save_dir=save_dir,
    )

    report_path = os.path.join(save_dir, "economic_interpretation_report.txt")
    generate_economic_interpretation_report(
        df_characteristics=df_chars,
        analysis_dict=analysis_dict,
        save_path=report_path,
    )

    return df_chars, analysis_dict


# ---------------------------------------------------------------------
# 7. main
# ---------------------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = 5  # risky assets
    market_params, pref_params, train_params = make_lrr_multi_configs(
        d=d,
        preference_type="CRRA",
    )

    print("=" * 72)
    print("[LRR Multi-asset] PG-DPO full policy 학습 시작")
    print(f"Device: {device}")
    print(
        f"d={market_params.d}, m={market_params.m}, "
        f"R={pref_params.R:.3f}, psi={pref_params.psi:.3f}, delta={pref_params.delta:.3f}"
    )
    print(
        f"W_min={market_params.W_min}, W_max={market_params.W_max}, "
        f"y_min={market_params.y_min}, y_max={market_params.y_max}"
    )
    print("=" * 72)

    trainer = build_lrr_trainer(
        market_params=market_params,
        pref_params=pref_params,
        train_params=train_params,
        device=device,
    )

    trainer.train()

    # ------------------------------------------------------------------
    # 1단계: 기본 PG-DPO policy 평가
    # ------------------------------------------------------------------
    eval_stats = trainer.evaluate(
        num_paths=4096,
        n_steps=train_params.n_steps,
    )

    print("-" * 72)
    print("[LRR Multi-asset] Evaluation summary (full PG-DPO policy)")
    print(f"  J (CRRA objective): {eval_stats.get('J', 0):.6e}")
    print(f"  CRRA-CE:            {eval_stats.get('CE', 0):.6e}")
    print(f"  J_EZ (EZ log U0):   {eval_stats.get('J_EZ', 0)}")
    print(f"  EZ-CE (exp(logU0)): {eval_stats.get('EZ_CE', 0)}")
    print(f"  Ruin penalty:       {eval_stats.get('ruin_penalty', 0):.6e}")
    print(f"  W_mean:             {eval_stats.get('W_mean', 0):.4f}")
    print(f"  W_final_mean:       {eval_stats.get('W_final_mean', 0):.4f}")
    print(f"  W_min:              {eval_stats.get('W_min', 0):.4f}")
    print("-" * 72)

    # 결과 저장 디렉토리
    out_dir = "./hedging_analysis"
    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 2단계: LRR multi-asset hedging surface + analytic myopic
    # ------------------------------------------------------------------
    results = analyze_hedging_surface(
        trainer_full=trainer,
        market_params=market_params,
        pref_params=pref_params,
        device=device,
        n_W=25,
        n_Y=25,
    )

    # 기존처럼 asset 1만 빠르게 보고 싶으면 이 부분 유지
    plot_hedging_surface(
        results=results,
        asset_index=0,
        save_prefix=None,
    )

    # Multi-asset 종합 hedging 분석(모든 asset contour + 특성 table/plot)
    run_comprehensive_hedging_analysis(
        results=results,
        market_params=market_params,
        paths=None,
        save_dir=out_dir,
    )

    # ------------------------------------------------------------------
    # 3단계 (4.4): Monte Carlo path-wise 성능 비교
    # ------------------------------------------------------------------
    print("=" * 80)
    print("[4.4] Monte Carlo path-wise performance (PG-DPO vs analytic myopic)")
    mc_results = run_monte_carlo_pathwise_experiment(
        results=results,
        market_params=market_params,
        pref_params=pref_params,
        n_paths=4000,
        n_steps=train_params.n_steps,
        save_dir=out_dir,
    )

    if isinstance(mc_results, dict):
        W_T_pgdpo = mc_results.get("W_T_mean_pgdpo")
        W_T_myo = mc_results.get("W_T_mean_myopic")
        CE_pgdpo = mc_results.get("CE_pgdpo")
        CE_myo = mc_results.get("CE_myopic")

        if W_T_pgdpo is not None and W_T_myo is not None:
            print(f"  Mean terminal wealth (PG-DPO): {W_T_pgdpo:.4f}")
            print(f"  Mean terminal wealth (myopic): {W_T_myo:.4f}")
        if CE_pgdpo is not None and CE_myo is not None:
            print(f"  Certainty equivalent (PG-DPO): {CE_pgdpo:.4f}")
            print(f"  Certainty equivalent (myopic): {CE_myo:.4f}")

        print("  [MC result keys]", list(mc_results.keys()))

    # ------------------------------------------------------------------
    # 4단계 (4.5): Robustness 실험
    # ------------------------------------------------------------------
    print("=" * 80)
    print("[4.5] Robustness experiments (parameter perturbations)")
    robust_results = run_robustness_experiments(
        results=results,
        market_params=market_params,
        pref_params=pref_params,
        n_paths=4000,
        n_steps=train_params.n_steps,
        save_dir=out_dir,
    )

    if isinstance(robust_results, dict):
        print("  [Robustness result keys]", list(robust_results.keys()))

    # ------------------------------------------------------------------
    # 5단계 (4.6): PG-DPO 구조 기반 hedging decomposition
    # ------------------------------------------------------------------
    print("=" * 80)
    print("[4.6] PG-DPO hedging decomposition (policy vs myopic vs hedge)")
    hedge_decomp = compute_pgdpo_hedging_decomposition(results)

    if isinstance(hedge_decomp, dict):
        print("  [Hedging decomposition keys]", list(hedge_decomp.keys()))

    print("=" * 80)
    print("FULL LRR MULTI-ASSET HEDGING ANALYSIS COMPLETE")
    print(f"All figures and reports saved under: {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
