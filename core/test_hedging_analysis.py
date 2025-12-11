# -*- coding: utf-8 -*-
"""
Test Script: Comprehensive Hedging Analysis with Mock Data
===========================================================

이 스크립트는 실제 학습 없이 분석 모듈을 테스트합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# Mock MarketParams class
@dataclass
class MarketParams:
    d: int = 5
    m: int = 1
    r: float = 0.02
    mu0: np.ndarray = None
    sigma0: np.ndarray = None
    kappa_y: float = 0.4
    y_bar: float = 0.4
    xi: float = 0.1
    y0: float = 0.4
    w0: float = 1.0
    
    def __post_init__(self):
        if self.mu0 is None:
            # Declining returns: Asset 1 highest, Asset 5 lowest
            self.mu0 = np.linspace(0.08, 0.04, self.d)
        if self.sigma0 is None:
            # Declining volatilities
            self.sigma0 = np.linspace(0.20, 0.12, self.d)
        
        # Add LRR correlations
        self.rho_Y = np.linspace(0.60, 0.20, self.d)  # Declining correlation with Y


def generate_mock_policies(nW=50, nY=50, d=5):
    """
    Generate mock policies for testing
    
    Returns
    -------
    pi_full : (nW, nY, d)
    pi_myo : (nW, nY, d)
    W_grid : (nW,)
    Y_grid : (nY,)
    """
    
    W_min, W_max = 0.05, 0.7
    Y_min, Y_max = 0.1, 0.7
    
    W_grid = np.linspace(W_min, W_max, nW)
    Y_grid = np.linspace(Y_min, Y_max, nY)
    
    W_mesh, Y_mesh = np.meshgrid(W_grid, Y_grid, indexing='ij')
    
    # Full policy: state-dependent, heterogeneous across assets
    pi_full = np.zeros((nW, nY, d))
    
    for i in range(d):
        # Asset-specific parameters
        alpha_W = 1.0 + 0.2 * i  # Wealth sensitivity increases with asset
        alpha_Y = 0.8 - 0.1 * i  # State sensitivity decreases
        base = 0.3 + 0.1 * (d - i - 1)  # Higher base for "better" assets
        
        # Full policy: increases with W and Y, but asset-specific
        pi_full[:, :, i] = base + alpha_W * W_mesh + alpha_Y * Y_mesh
        
        # Add some nonlinearity
        pi_full[:, :, i] += 0.1 * np.sin(3 * W_mesh) * np.cos(2 * Y_mesh)
    
    # Clip to realistic range
    pi_full = np.clip(pi_full, 0.0, 1.5)
    
    # Myopic policy: only depends on Y (expected return), not on W
    pi_myo = np.zeros((nW, nY, d))
    
    for i in range(d):
        # Myopic: proportional to Sharpe ratio, increases with Y
        sharpe_base = 0.4 - 0.02 * i  # Declining Sharpe ratios
        pi_myo[:, :, i] = (0.5 + 1.5 * Y_mesh) * sharpe_base * 2.0
        
    # Clip
    pi_myo = np.clip(pi_myo, 0.0, 2.5)
    
    return pi_full, pi_myo, W_grid, Y_grid


def test_comprehensive_analysis():
    """
    Run comprehensive analysis with mock data
    """
    
    print("\n" + "="*80)
    print("TEST: Comprehensive Hedging Analysis with Mock Data")
    print("="*80 + "\n")
    
    # 1. Generate mock data
    print("Generating mock data...")
    market_params = MarketParams()
    pi_full, pi_myo, W_grid, Y_grid = generate_mock_policies(nW=50, nY=50, d=5)
    
    print(f"  - pi_full shape: {pi_full.shape}")
    print(f"  - pi_myo shape: {pi_myo.shape}")
    print(f"  - W_grid: [{W_grid.min():.2f}, {W_grid.max():.2f}], n={len(W_grid)}")
    print(f"  - Y_grid: [{Y_grid.min():.2f}, {Y_grid.max():.2f}], n={len(Y_grid)}")
    print()
    
    # 2. Run comprehensive analysis
    print("Running comprehensive hedging analysis...\n")
    
    from comprehensive_hedging_analysis import comprehensive_hedging_analysis
    
    df_characteristics, analysis_dict = comprehensive_hedging_analysis(
        pi_full=pi_full,
        pi_myo=pi_myo,
        W_grid=W_grid,
        Y_grid=Y_grid,
        market_params=market_params,
        paths=None,  # No simulation paths
        save_dir='./hedging_analysis_test'
    )
    
    # 3. Display key results
    print("\n" + "="*80)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("\nKey Results:")
    print("-" * 80)
    print(df_characteristics[['Asset', 'μ (Return)', 'Sharpe Ratio', 'ρ(R,Y)', '|π_hedge|']].to_string(index=False))
    print("-" * 80)
    
    print("\nCorrelations:")
    corr = analysis_dict['correlations']
    print(f"  Hedging vs ρ(R,Y):   {corr['hedging_vs_rho_Y']:7.3f}  ← Should be high!")
    print(f"  Hedging vs β_LRR:    {corr['hedging_vs_beta_LRR']:7.3f}")
    print(f"  Hedging vs Sharpe:   {corr['hedging_vs_sharpe']:7.3f}")
    print(f"  Hedging vs Vol:      {corr['hedging_vs_vol']:7.3f}")
    
    print("\n" + "="*80)
    print("Check ./hedging_analysis_test/ for all generated files:")
    print("  - 5 hedging surface plots (PNG)")
    print("  - Characteristics table (PNG)")
    print("  - Hedging vs characteristics (PNG)")
    print("  - Bar chart (PNG)")
    print("  - CSV data")
    print("  - Economic interpretation report (TXT)")
    print("="*80 + "\n")
    
    return df_characteristics, analysis_dict


if __name__ == "__main__":
    # Run test
    df, analysis = test_comprehensive_analysis()
    
    print("\n🎉 TEST PASSED!")
    print("\nNext steps:")
    print("1. Check the generated plots in ./hedging_analysis_test/")
    print("2. Read economic_interpretation.txt")
    print("3. Replace mock data with your actual trained policies")
    print("4. Run on your real data!")
