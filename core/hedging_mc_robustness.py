# -*- coding: utf-8 -*-
"""
Created on Wed Dec 10 15:05:56 2025

@author: WONCHAN
"""

# hedging_mc_robustness.py

import os
import math
from typing import Dict, Any
import torch

import numpy as np
import matplotlib.pyplot as plt


def compute_var_cvar(samples, alpha: float = 0.05):
    """
    samples: 1D array-like (e.g. terminal wealth or loss)
    alpha  : tail level, e.g. 0.05 for 5% VaR/CVaR
    """
    x = np.asarray(samples).reshape(-1)
    var = np.quantile(x, alpha)
    cvar = x[x <= var].mean()
    return float(var), float(cvar)


def _nearest_index(x: float, grid: np.ndarray) -> int:
    idx = np.searchsorted(grid, x)
    n = grid.shape[0]
    if idx <= 0:
        return 0
    if idx >= n:
        return n - 1
    left = grid[idx - 1]
    right = grid[idx]
    if abs(x - left) <= abs(right - x):
        return idx - 1
    return idx


def build_policy_from_grid(pi_grid, W_grid, Y_grid):
    """
    Build a simple nearest-neighbour policy π(W, Y) from grid values.

    Supports the following input shapes for pi_grid:
      - (n_W, n_Y, d)
      - (d, n_W, n_Y)
      - (n_W * n_Y, d)
    """
    pi_arr = np.asarray(pi_grid, dtype=float)
    W_grid = np.asarray(W_grid, dtype=float)
    Y_grid = np.asarray(Y_grid, dtype=float)

    n_W = W_grid.shape[0]
    n_Y = Y_grid.shape[0]

    if pi_arr.ndim == 3:
        if pi_arr.shape[0] == n_W and pi_arr.shape[1] == n_Y:
            pi_mesh = pi_arr
        elif pi_arr.shape[1] == n_W and pi_arr.shape[2] == n_Y:
            pi_mesh = np.transpose(pi_arr, (1, 2, 0))
        else:
            flat = pi_arr.reshape(-1)
            d = flat.size // (n_W * n_Y)
            pi_mesh = flat.reshape(n_W, n_Y, d)
    elif pi_arr.ndim == 2:
        N, d = pi_arr.shape
        if N != n_W * n_Y:
            raise ValueError(
                f"pi_grid has shape {pi_arr.shape}, but n_W*n_Y = {n_W*n_Y}."
            )
        pi_mesh = pi_arr.reshape(n_W, n_Y, d)
    else:
        flat = pi_arr.reshape(-1)
        d = flat.size // (n_W * n_Y)
        pi_mesh = flat.reshape(n_W, n_Y, d)

    d = pi_mesh.shape[2]

    def policy(W, Y):
        W_arr = np.asarray(W, dtype=float)
        Y_arr = np.asarray(Y, dtype=float)

        scalar_input = (W_arr.ndim == 0)
        W_flat = np.atleast_1d(W_arr)
        Y_flat = np.atleast_1d(Y_arr)

        W_flat = np.clip(W_flat, W_grid[0], W_grid[-1])
        Y_flat = np.clip(Y_flat, Y_grid[0], Y_grid[-1])

        idx_W = np.searchsorted(W_grid, W_flat)
        idx_W = np.clip(idx_W, 1, n_W - 1)
        left_W = W_grid[idx_W - 1]
        right_W = W_grid[idx_W]
        use_right = (np.abs(W_flat - right_W) < np.abs(W_flat - left_W))
        idx_W = idx_W - 1
        idx_W[use_right] += 1

        idx_Y = np.searchsorted(Y_grid, Y_flat)
        idx_Y = np.clip(idx_Y, 1, n_Y - 1)
        left_Y = Y_grid[idx_Y - 1]
        right_Y = Y_grid[idx_Y]
        use_right_y = (np.abs(Y_flat - right_Y) < np.abs(Y_flat - left_Y))
        idx_Y = idx_Y - 1
        idx_Y[use_right_y] += 1

        vals = pi_mesh[idx_W, idx_Y, :]

        if scalar_input:
            return vals[0]
        return vals

    return policy


def simulate_lrr_paths(policy,
                       market_params,
                       *,
                       n_paths: int = 4000,
                       n_steps: int = 40,
                       T: float = None,
                       W0: float = None,
                       Y0: float = None,
                       seed: int = 0) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    d = int(market_params.d)
    r = float(market_params.r)
    T = float(T if T is not None else market_params.T)

    mu0 = np.asarray(market_params.mu0, dtype=float).reshape(d)
    sigma0 = np.asarray(market_params.sigma0, dtype=float).reshape(d)

    rho_y = np.asarray(getattr(market_params, "rho_y", np.zeros(d)),
                       dtype=float).reshape(d)

    kappa_y = float(market_params.kappa_y)
    y_bar = float(market_params.y_bar)
    xi = float(market_params.xi)

    if W0 is None:
        W0 = float(getattr(market_params, "w0", 1.0))
    if Y0 is None:
        Y0 = float(getattr(market_params, "y0", y_bar))

    W_min = float(getattr(market_params, "W_min", 0.0))
    leverage_max = float(getattr(market_params, "leverage_max", 10.0))

    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)

    W_paths = np.zeros((n_paths, n_steps + 1), dtype=float)
    Y_paths = np.zeros((n_paths, n_steps + 1), dtype=float)
    ruin_flags = np.zeros(n_paths, dtype=bool)

    W_paths[:, 0] = W0
    Y_paths[:, 0] = Y0

    excess = mu0 - r

    for t in range(n_steps):
        W_t = W_paths[:, t]
        Y_t = Y_paths[:, t]

        Z_y = rng.standard_normal(size=n_paths)
        Z_indep = rng.standard_normal(size=(n_paths, d))
        rho_clipped = np.clip(rho_y, -0.999, 0.999)
        sqrt_one_minus_rho2 = np.sqrt(1.0 - rho_clipped ** 2)
        Z_assets = (rho_clipped[None, :] * Z_y[:, None] +
                    sqrt_one_minus_rho2[None, :] * Z_indep)

        for i in range(n_paths):
            if ruin_flags[i]:
                W_paths[i, t + 1] = W_t[i]
                Y_paths[i, t + 1] = Y_t[i]
                continue

            W_i = W_t[i]
            Y_i = Y_t[i]

            if W_i <= 0.0:
                W_paths[i, t + 1] = W_i
                Y_paths[i, t + 1] = Y_i
                ruin_flags[i] = True
                continue

            pi_i = np.asarray(policy(float(W_i), float(Y_i)),
                              dtype=float).reshape(d)
            lev = np.sum(np.abs(pi_i))
            if lev > leverage_max and lev > 0.0:
                pi_i = pi_i * (leverage_max / lev)

            ret_rf = r * dt
            shock = sigma0 * sqrt_dt * Z_assets[i]
            ret_excess = excess * dt + shock
            port_ret = ret_rf + np.dot(pi_i, ret_excess)

            W_new = W_i * (1.0 + port_ret)
            Y_new = Y_i + kappa_y * (y_bar - Y_i) * dt + xi * sqrt_dt * Z_y[i]

            W_paths[i, t + 1] = max(W_new, 0.0)
            Y_paths[i, t + 1] = Y_new

            if W_paths[i, t + 1] < W_min:
                ruin_flags[i] = True

    return {
        "W_paths": W_paths,
        "Y_paths": Y_paths,
        "ruin_flags": ruin_flags,
        "dt": dt,
    }


def compute_crra_ce(W_T: np.ndarray, R: float) -> Dict[str, float]:
    W_T = np.asarray(W_T, dtype=float)
    W_T_clipped = np.maximum(W_T, 1e-8)

    if abs(R - 1.0) < 1e-8:
        util = np.log(W_T_clipped)
        U_mean = float(np.mean(util))
        CE = float(np.exp(U_mean))
    else:
        power = 1.0 - R
        U = (W_T_clipped ** power) / power
        U_mean = float(np.mean(U))
        CE = float(max(U_mean * power, 1e-12) ** (1.0 / power))

    return {"U_mean": U_mean, "CE": CE}


def run_monte_carlo_pathwise_experiment(results: Dict[str, Any],
                                        market_params,
                                        pref_params,
                                        *,
                                        n_paths: int = 4000,
                                        n_steps: int = 40,
                                        seed: int = 0,
                                        save_dir: str = "./hedging_analysis"
                                        ) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)

    W_grid = np.asarray(results["W_grid"], dtype=float)
    Y_grid = np.asarray(results["Y_grid"], dtype=float)
    pi_full = np.asarray(results["pi_full"], dtype=float)
    pi_myo = np.asarray(results["pi_myopic"], dtype=float)

    policy_full = build_policy_from_grid(pi_full, W_grid, Y_grid)
    policy_myo = build_policy_from_grid(pi_myo, W_grid, Y_grid)

    sim_full = simulate_lrr_paths(
        policy_full,
        market_params,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
    )
    sim_myo = simulate_lrr_paths(
        policy_myo,
        market_params,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed + 1,
    )

    W_T_full = sim_full["W_paths"][:, -1]
    W_T_myo = sim_myo["W_paths"][:, -1]

    crra_full = compute_crra_ce(W_T_full, pref_params.R)
    crra_myo = compute_crra_ce(W_T_myo, pref_params.R)

    ruin_full = float(np.mean(sim_full["ruin_flags"]))
    ruin_myo = float(np.mean(sim_myo["ruin_flags"]))

    W_mean_full = np.mean(sim_full["W_paths"], axis=0)
    W_mean_myo = np.mean(sim_myo["W_paths"], axis=0)

    t_grid = np.linspace(0.0, market_params.T, n_steps + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(t_grid, W_mean_full, label="PG-DPO full policy")
    plt.plot(t_grid, W_mean_myo, label="Analytic myopic policy", linestyle="--")
    plt.xlabel("Time")
    plt.ylabel("Mean wealth")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "mc_mean_wealth_paths.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    bins = 50
    plt.hist(W_T_full, bins=bins, alpha=0.6, label="PG-DPO full policy")
    plt.hist(W_T_myo, bins=bins, alpha=0.6, label="Analytic myopic policy")
    plt.xlabel("Terminal wealth $W_T$")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "mc_terminal_wealth_hist.png"), dpi=150)
    plt.close()

    var5_full, cvar5_full = compute_var_cvar(W_T_full, alpha=0.05)
    var5_myo, cvar5_myo = compute_var_cvar(W_T_myo, alpha=0.05)

    summary = {
        "full": {
            "CRRA_U_mean": crra_full["U_mean"],
            "CRRA_CE": crra_full["CE"],
            "ruin_prob": ruin_full,
            "W_T_mean": float(np.mean(W_T_full)),
            "W_T_std": float(np.std(W_T_full)),
            "VaR5": var5_full,
            "CVaR5": cvar5_full,
        },
        "myopic": {
            "CRRA_U_mean": crra_myo["U_mean"],
            "CRRA_CE": crra_myo["CE"],
            "ruin_prob": ruin_myo,
            "W_T_mean": float(np.mean(W_T_myo)),
            "W_T_std": float(np.std(W_T_myo)),
            "VaR5": var5_myo,
            "CVaR5": cvar5_myo,
        },
    }

    with open(os.path.join(save_dir, "mc_pathwise_summary.txt"),
              "w", encoding="utf-8") as f:
        f.write("MONTE CARLO PATH-WISE PERFORMANCE "
                "(PG-DPO full vs analytic myopic)\n")
        f.write("=" * 72 + "\n\n")
        for name in ["full", "myopic"]:
            s = summary[name]
            f.write(f"{name.upper()} policy\n")
            f.write(f"  CRRA U-mean:   {s['CRRA_U_mean']:.6e}\n")
            f.write(f"  CRRA CE:       {s['CRRA_CE']:.6f}\n")
            f.write(f"  Ruin prob:     {s['ruin_prob']:.6e}\n")
            f.write(f"  E[W_T]:        {s['W_T_mean']:.6f}\n")
            f.write(f"  Std[W_T]:      {s['W_T_std']:.6f}\n")
            f.write(f"  VaR_5%:        {s['VaR5']:.6f}\n")
            f.write(f"  CVaR_5%:       {s['CVaR5']:.6f}\n")
            f.write("\n")

        diff_CE = summary["full"]["CRRA_CE"] - summary["myopic"]["CRRA_CE"]
        f.write(f"Difference in CE (full - myopic): {diff_CE:.6f}\n")

    return {
        "summary": summary,
        "sim_full": sim_full,
        "sim_myo": sim_myo,
    }


def _clone_market_params(market_params, mu_scale=1.0,
                         sigma_scale=1.0, rho_shift=0.0):
    mu_new = np.asarray(market_params.mu0, dtype=float) * mu_scale
    sigma_new = np.asarray(market_params.sigma0, dtype=float) * sigma_scale
    rho_old = np.asarray(getattr(market_params, "rho_y",
                                 np.zeros_like(mu_new)))
    rho_new = np.clip(rho_old + rho_shift, -0.95, 0.95)

    cls = type(market_params)
    mp_new = cls(
        d=market_params.d,
        m=market_params.m,
        r=market_params.r,
        T=market_params.T,
        mu0=mu_new,
        sigma0=sigma_new,
        kappa_y=market_params.kappa_y,
        y_bar=market_params.y_bar,
        xi=market_params.xi,
        y0=market_params.y0,
        w0=market_params.w0,
    )
    for attr in ["W_min", "W_max", "y_min", "y_max",
                 "leverage_max", "c_ratio_max"]:
        if hasattr(market_params, attr):
            setattr(mp_new, attr, getattr(market_params, attr))
    setattr(mp_new, "rho_y", rho_new)
    return mp_new


def run_robustness_experiments(results: Dict[str, Any],
                               market_params,
                               pref_params,
                               *,
                               n_paths: int = 4000,
                               n_steps: int = 40,
                               seed: int = 0,
                               save_dir: str = "./hedging_analysis"
                               ) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)

    scenarios = [
        ("baseline", 1.0, 1.0, 0.0),
        ("mu_down_20pct", 0.8, 1.0, 0.0),
        ("mu_up_20pct", 1.2, 1.0, 0.0),
        ("sigma_up_20pct", 1.0, 1.2, 0.0),
        ("rho_up_0.1", 1.0, 1.0, 0.1),
        ("rho_down_0.1", 1.0, 1.0, -0.1),
    ]

    W_grid = np.asarray(results["W_grid"], dtype=float)
    Y_grid = np.asarray(results["Y_grid"], dtype=float)
    pi_full = np.asarray(results["pi_full"], dtype=float)
    pi_myo = np.asarray(results["pi_myopic"], dtype=float)

    policy_full_base = build_policy_from_grid(pi_full, W_grid, Y_grid)
    policy_myo_base = build_policy_from_grid(pi_myo, W_grid, Y_grid)

    records = []

    for k, (name, mu_scale, sigma_scale, rho_shift) in enumerate(scenarios):
        mp = _clone_market_params(market_params, mu_scale,
                                  sigma_scale, rho_shift)

        sim_full = simulate_lrr_paths(
            policy_full_base,
            mp,
            n_paths=n_paths,
            n_steps=n_steps,
            seed=seed + 100 * k,
        )
        sim_myo = simulate_lrr_paths(
            policy_myo_base,
            mp,
            n_paths=n_paths,
            n_steps=n_steps,
            seed=seed + 100 * k + 1,
        )

        W_T_full = sim_full["W_paths"][:, -1]
        W_T_myo = sim_myo["W_paths"][:, -1]

        crra_full = compute_crra_ce(W_T_full, pref_params.R)
        crra_myo = compute_crra_ce(W_T_myo, pref_params.R)

        ruin_full = float(np.mean(sim_full["ruin_flags"]))
        ruin_myo = float(np.mean(sim_myo["ruin_flags"]))

        records.append({
            "scenario": name,
            "mu_scale": mu_scale,
            "sigma_scale": sigma_scale,
            "rho_shift": rho_shift,
            "CE_full": crra_full["CE"],
            "CE_myo": crra_myo["CE"],
            "CE_diff_full_minus_myo":
                crra_full["CE"] - crra_myo["CE"],
            "ruin_full": ruin_full,
            "ruin_myo": ruin_myo,
        })

    import pandas as pd

    df = pd.DataFrame.from_records(records)
    csv_path = os.path.join(save_dir, "robustness_summary.csv")
    df.to_csv(csv_path, index=False)

    x = np.arange(len(scenarios))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, df["CE_full"], width=width, label="PG-DPO full")
    plt.bar(x + width / 2, df["CE_myo"], width=width,
            label="Analytic myopic")
    plt.xticks(x, df["scenario"], rotation=30, ha="right")
    plt.ylabel("CRRA CE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir,
                             "robustness_ce_by_scenario.png"),
                dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, df["ruin_full"], width=width,
            label="PG-DPO full")
    plt.bar(x + width / 2, df["ruin_myo"], width=width,
            label="Analytic myopic")
    plt.xticks(x, df["scenario"], rotation=30, ha="right")
    plt.ylabel("Ruin probability")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir,
                             "robustness_ruin_by_scenario.png"),
                dpi=150)
    plt.close()

    return {"df": df}


def compute_pgdpo_hedging_decomposition(results: dict):
    pi_full = results["pi_full"]
    pi_myo = results["pi_myopic"]
    W_grid = results["W_grid"]
    Y_grid = results["Y_grid"]

    def to_np(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    pi_full = to_np(pi_full)
    pi_myo = to_np(pi_myo)
    W_grid = to_np(W_grid)
    Y_grid = to_np(Y_grid)

    n_W = W_grid.shape[0]
    n_Y = Y_grid.shape[0]

    if pi_full.ndim == 2:
        n_points, d = pi_full.shape
        expected = n_W * n_Y
        if n_points != expected:
            raise ValueError(
                f"pi_full has {n_points} points, but W_grid x Y_grid = {expected}"
            )
        pi_full_grid = pi_full.reshape(n_W, n_Y, d)
        pi_myo_grid = pi_myo.reshape(n_W, n_Y, d)
    elif pi_full.ndim == 3:
        nW2, nY2, d = pi_full.shape
        if nW2 != n_W or nY2 != n_Y:
            raise ValueError(
                f"pi_full grid shape {(nW2, nY2)} "
                f"does not match W/Y grids {(n_W, n_Y)}"
            )
        pi_full_grid = pi_full
        if pi_myo.ndim == 2:
            pi_myo_grid = pi_myo.reshape(n_W, n_Y, d)
        elif pi_myo.ndim == 3:
            pi_myo_grid = pi_myo
        else:
            raise ValueError(
                f"pi_myopic must be 2D or 3D, got ndim={pi_myo.ndim}"
            )
    else:
        raise ValueError(
            f"pi_full must be 2D or 3D, got ndim={pi_full.ndim}"
        )

    pi_hedge_grid = pi_full_grid - pi_myo_grid

    mean_abs_hedge_per_asset = np.mean(np.abs(pi_hedge_grid), axis=(0, 1))
    overall_mean_abs_hedge = float(mean_abs_hedge_per_asset.mean())

    hedge_dict = {
        "pi_full_grid": pi_full_grid,
        "pi_myo_grid": pi_myo_grid,
        "pi_hedge_grid": pi_hedge_grid,
        "mean_abs_hedge_per_asset": mean_abs_hedge_per_asset,
        "overall_mean_abs_hedge": overall_mean_abs_hedge,
    }

    print("-" * 72)
    print("[PG-DPO Hedging Decomposition]")
    for j in range(mean_abs_hedge_per_asset.shape[0]):
        print(
            f"  Asset {j+1:2d}: mean |pi_full - pi_myo| = "
            f"{mean_abs_hedge_per_asset[j]:.4f}"
        )
    print(f"  Overall mean |hedge|: {overall_mean_abs_hedge:.4f}")
    print("-" * 72)

    return hedge_dict
