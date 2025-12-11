# -*- coding: utf-8 -*-
"""
Integration Example: Add to your run_lrr_multiasset_hedging.py
================================================================

기존 코드의 hedging demand 분석 부분을 이 코드로 교체하세요.
"""

# 1. Import the comprehensive analysis module
from comprehensive_hedging_analysis import comprehensive_hedging_analysis

# 2. In your main() function, after computing pi_full and pi_myo:

def main():
    # ... (기존 코드: trainer 학습, evaluation 등)
    
    # Compute policies on grid
    print("\n" + "="*80)
    print("[Hedging Demand] Computing policies on state grid...")
    print("="*80)
    
    # Create state grids
    W_min, W_max = 0.05, 0.7
    Y_min, Y_max = 0.1, 0.7
    nW, nY = 50, 50
    
    W_grid = np.linspace(W_min, W_max, nW)
    Y_grid = np.linspace(Y_min, Y_max, nY)
    W_mesh, Y_mesh = np.meshgrid(W_grid, Y_grid, indexing='ij')
    
    # Compute full policy
    states_grid = np.stack([W_mesh, Y_mesh], axis=-1)  # (nW, nY, 2)
    states_flat = states_grid.reshape(-1, 2)
    
    with torch.no_grad():
        states_torch = torch.as_tensor(states_flat, dtype=torch.float32, device=device)
        pi_full_flat = portfolio_policy(states_torch).cpu().numpy()  # (nW*nY, d)
    
    pi_full = pi_full_flat.reshape(nW, nY, market_params.d)  # (nW, nY, d)
    
    # Compute myopic policy (theory)
    # π_myo = (Σ^-1 μ) / R
    mu = market_params.mu0  # (d,)
    Sigma = np.diag(market_params.sigma0**2)  # (d, d)
    R = pref_params.R
    
    Sigma_inv = np.linalg.inv(Sigma)
    pi_myo_vec = Sigma_inv @ mu / R  # (d,)
    pi_myo = np.tile(pi_myo_vec, (nW, nY, 1))  # (nW, nY, d)
    
    # ============================================================
    # 🎯 ADD THIS: Comprehensive hedging analysis
    # ============================================================
    
    print("\n" + "="*80)
    print("Running comprehensive hedging analysis...")
    print("="*80 + "\n")
    
    df_characteristics, analysis_dict = comprehensive_hedging_analysis(
        pi_full=pi_full,
        pi_myo=pi_myo,
        W_grid=W_grid,
        Y_grid=Y_grid,
        market_params=market_params,
        paths=paths,  # Optional: pass if you have simulation paths
        save_dir='./hedging_analysis'
    )
    
    # ============================================================
    # That's it! This single function call will:
    # 1. Generate all asset plots (5 figures for d=5)
    # 2. Create characteristics analysis plots
    # 3. Generate economic interpretation report
    # 4. Save everything to ./hedging_analysis/
    # ============================================================
    
    print("\n" + "="*80)
    print("All analyses complete!")
    print("Check ./hedging_analysis/ for results")
    print("="*80 + "\n")


# ============================================================
# ALTERNATIVE: If you want to customize the analysis
# ============================================================

def main_with_customization():
    # ... (기존 코드)
    
    # Step 1: Asset characteristics
    from comprehensive_hedging_analysis import analyze_asset_characteristics
    
    pi_hedge = pi_full - pi_myo
    pi_hedge_avg = np.abs(pi_hedge).mean(axis=(0, 1))
    
    df_chars, analysis_dict = analyze_asset_characteristics(
        market_params, pi_hedge_avg, W_grid, Y_grid, paths
    )
    
    print("Asset Characteristics:")
    print(df_chars)
    
    # Step 2: Plot specific assets only
    from comprehensive_hedging_analysis import plot_all_assets_hedging
    
    plot_all_assets_hedging(
        pi_full, pi_myo, W_grid, Y_grid, market_params,
        save_dir='./figures', dpi=200  # Higher DPI for publication
    )
    
    # Step 3: Characteristics analysis
    from comprehensive_hedging_analysis import plot_characteristics_analysis
    
    plot_characteristics_analysis(
        df_chars, analysis_dict,
        save_dir='./figures', dpi=200
    )
    
    # Step 4: Economic report
    from comprehensive_hedging_analysis import generate_economic_interpretation_report
    
    generate_economic_interpretation_report(
        df_chars, analysis_dict,
        save_path='./economic_interpretation.txt'
    )


# ============================================================
# QUICK FIX: If you already have pi_full and pi_myo
# ============================================================

if __name__ == "__main__":
    # Assuming you already ran your code and have:
    # - pi_full: (nW, nY, d) array
    # - pi_myo: (nW, nY, d) array
    # - W_grid, Y_grid: 1D arrays
    # - market_params: MarketParams object
    
    from comprehensive_hedging_analysis import comprehensive_hedging_analysis
    
    df, analysis = comprehensive_hedging_analysis(
        pi_full=pi_full,
        pi_myo=pi_myo,
        W_grid=W_grid,
        Y_grid=Y_grid,
        market_params=market_params,
        save_dir='./hedging_analysis'
    )
    
    # Done! Check ./hedging_analysis/ folder
