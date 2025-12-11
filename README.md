# Epstein–Zin Utility RL Sandbox

This repository implements a small reinforcement-learning sandbox for
continuous-time consumption–investment problems with Epstein–Zin or CRRA
preferences. It contains a lightweight simulator for long-run risk markets,
neural network policies for portfolio weights and consumption, and training
loops based on a policy-gradient, deep portfolio optimization (PGDPO) routine.

## Project layout

- **`core/config.py`** – Parameter dataclasses for markets (`MarketParams`),
  preferences (`PreferenceParams`), and training (`TrainParams`).
- **`core/market.py`** – `LongRunRiskMarket` simulates wealth and state-factor
  paths given policy networks, using Euler–Maruyama discretization and stores
  histories of wealth, state, consumption, and portfolio weights.
- **`core/policies.py`** – Lightweight MLP implementations for portfolio and
  consumption policies. Portfolio outputs use `tanh` to bound leverage; the
  consumption head uses `softplus` to keep spending positive.
- **`core/value_nets.py`** – Value-network MLP producing scalar state values
  for critic-style baselines.
- **`core/ez_utility.py`** – Epstein–Zin utility helper with CRRA limit,
  aggregators, marginal derivatives, and certainty-equivalent helpers for both
  CRRA and EZ-like metrics.
- **`core/trainer_pgdpo.py`** – Training loops for CRRA and EZ objectives:
  - `BasePGDPOTrainer` orchestrates simulation, objective computation, and
    gradient steps for actor (portfolio + consumption) and critic.
  - `CRRAPGDPOTrainer` maximizes discounted CRRA utility.
  - `EZPGDPOTrainer` mixes CRRA and EZ log-utility objectives with optional
    ruin penalties and provides gradient diagnostics.
- **Hedging analysis utilities** – `core/comprehensive_hedging_analysis.py`
  and `core/hedging_mc_robustness.py` generate plots and reports for hedging
  demand, asset characteristics, and robustness checks. `core/integration_example.py`
  shows how to plug the analysis into training scripts, and
  `core/test_hedging_analysis.py` contains a mock-data smoke test.
- **Experiments** – Ready-to-run experiments under `experiments/`:
  - `run_lowdim_crra_ez.py` trains 1D market models under CRRA and EZ
    preferences and evaluates certainty equivalents.
  - `run_lrr_multiasset_hedging.py` (and the `hedging_analysis/` helpers) drive
    multi-asset hedging experiments.

### How the pieces fit together

1. **Build configs** – `MarketParams`, `PreferenceParams`, and `TrainParams`
   describe the data-generating process, utility curve, and training loop.
2. **Instantiate networks** – Portfolio (`PortfolioPolicy`), consumption
   (`ConsumptionPolicy`), and critic (`ValueNet`) networks live in
   `core/policies.py` and `core/value_nets.py`.
3. **Simulate paths** – `LongRunRiskMarket` in `core/market.py` evolves wealth
   and state factors for a batch of trajectories using Euler–Maruyama steps,
   storing histories for later analysis.
4. **Train** – `CRRAPGDPOTrainer` or `EZPGDPOTrainer` in
   `core/trainer_pgdpo.py` computes objectives (CRRA or EZ), backpropagates
   through simulated paths, and updates the networks. Optional ruin penalties
   discourage violating consumption or wealth floors.
5. **Analyze** – Hedge-demand diagnostics and robustness checks in
   `core/comprehensive_hedging_analysis.py` and `core/hedging_mc_robustness.py`
   consume stored paths to produce plots, tables, and sensitivity summaries.

## Requirements

Python 3.10+ with standard scientific stack is expected. Core dependencies
include:

- `torch` for neural networks and automatic differentiation
- `numpy`, `scipy`, `matplotlib`, `seaborn`, and `pandas` for simulation and
  analysis

Install the basics with:

```bash
pip install torch numpy scipy matplotlib seaborn pandas
```

If you plan to run hedging plots that save PDFs/PNGs, ensure Matplotlib has an
available backend (e.g., set `MPLBACKEND=Agg` in headless environments).

## Usage

1. **Train low-dimensional agents**

   ```bash
   python experiments/run_lowdim_crra_ez.py
   ```

   The script builds market, preference, and training configurations, runs a
   CRRA warm-up, optionally transfers weights to the EZ trainer, and prints
   certainty equivalent summaries.

   Key knobs live inside `make_lowdim_configs`:
   - **Market risk** – `mu0`, `sigma0`, and mean-reversion speed `kappa_y`.
   - **Constraints** – wealth floor `W_min` and minimum consumption ratio
     `c_min_ratio` to limit ruin.
   - **Preference** – CRRA uses `psi = 1/R`; EZ separates risk aversion and
     intertemporal substitution via a larger `psi`.
   - **Training** – rollout length `n_steps`, iteration budget `n_iters`, batch
     size, learning rates, and mixed-objective weights (`lambda_crra`,
     `lambda_ez`) for the EZ variant.

2. **Run hedging experiments**

   Use `experiments/run_lrr_multiasset_hedging.py` (plus the utilities in
   `experiments/hedging_analysis/`) to study multi-asset long-run risk hedging
   policies. After training, call the functions in
   `core/integration_example.py` or `core/comprehensive_hedging_analysis.py`
   to generate hedging-demand plots, asset characteristic tables, and economic
   interpretation reports.

   The hedging pipeline consumes stored trajectories (wealth `W`, state factors
   `Y`, consumption `C`, portfolio `Pi`) and produces:
   - Hedge-demand decomposition by state factor and horizon
   - Term-structure plots of risk prices and betas
   - Robustness tables from Monte Carlo perturbations

3. **Smoke-test plotting utilities**

   ```bash
   python core/test_hedging_analysis.py
   ```

   This script fabricates mock policies and market parameters to ensure the
   hedging analysis pipeline runs end-to-end without training.

## Configuration reference

`core/config.py` defines dataclasses you can tweak when wiring up your own
experiment scripts:

- **MarketParams** – dimensionality (`d`, `m`), risk-free rate `r`, horizon `T`,
  drifts/vols (`mu0`, `sigma0`), mean-reversion `kappa_y`, long-run mean `y_bar`,
  volatility of state shocks `xi`, initial states (`y0`, `w0`), and optional
  constraints (`W_min`, `c_min_ratio`).
- **PreferenceParams** – preference type (`CRRA` or `EZ`), risk aversion `R`,
  elasticity of intertemporal substitution `psi`, and discount rate `delta`.
- **TrainParams** – iteration budget, batch size, rollout length (`n_steps`),
  learning rates for actor/critic/costate, HJB/PMP coefficients, random seed,
  print/eval cadence, and EZ-specific weights (`lambda_crra`, `lambda_ez`,
  `w_ruin`).

## Tips for extending the sandbox

- Swap architectures: adjust hidden-layer sizes in `PortfolioPolicy`,
  `ConsumptionPolicy`, or `ValueNet` to experiment with model capacity.
- Change objectives: modify `EZPGDPOTrainer` to blend different certainty
  equivalents or to try alternative ruin-penalty schedules.
- Add factors/assets: increase `d` (assets) or `m` (state factors) in
  `MarketParams` and extend the policy input dimensions accordingly.
- Integrate logging: wrap trainer calls with your preferred logger to track
  loss curves and certainty-equivalent improvements.

## Notes

- `core/trainer_pgdpo.py` includes gradient-clipped EZ objective variants and
  ruin penalties (wealth and consumption floors) to stabilize training.
- The market simulator stores full path histories (`W`, `Y`, `C`, `Pi`) so you
  can feed trajectories directly into analysis functions.
