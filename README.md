# Monte Carlo Simulation of USDCAD Exchange Rate

> A first attempt at applying Geometric Brownian Motion (GBM) Monte Carlo simulation to forecast forex prices — with honest evaluation of what worked and what didn't.

## Method

This project uses **Geometric Brownian Motion (GBM)** to simulate future price paths of the **USDCAD** exchange rate. The approach:

1. **Calibrate** on Year 1 data (Sep 2023 – Feb 2025): estimate daily drift (μ) and volatility (σ) from log-returns
2. **Simulate** 10,000 forward paths for Year 2 (Feb 2025 – Jul 2026) using the GBM formula:

```
S(t+1) = S(t) * exp((μ - 0.5σ²)dt + σ√dt * Z)
```

where `Z ~ N(0,1)`

3. **Evaluate** against actual Year 2 data using RMSE, MAE, coverage, and final price error

### Key Parameters

| Parameter | Value |
|---|---|
| Training period | 399 daily returns |
| Daily μ (drift) | 0.000125 |
| Daily σ (volatility) | 0.003118 |
| Simulations | 10,000 paths |
| Horizon | 409 days |

## Results

### 1. Simulated Paths vs Reality

![Simulated Paths](output/plot1_paths.png)

50 randomly selected Monte Carlo paths (light blue) with the median path (orange dashed) overlaid on the actual USDCAD price (red). The GBM median trends upward while reality stayed nearly flat — a fundamental mismatch.

### 2. Fan Chart (Confidence Bands)

![Fan Chart](output/plot2_fan.png)

The 5%–95% confidence band (blue shading) widens over time as uncertainty accumulates. The actual price stayed within the band (97.8% coverage), but the band is too wide to be practically useful for trading decisions.

### 3. Final Price Distribution

![Histogram](output/plot3_histogram.png)

Distribution of simulated final prices at end of Year 2. The real final price (red line) falls within the distribution but is left of the median (orange line), confirming the model's upward bias.

## Evaluation Metrics

| Metric | Value | Assessment |
|---|---|---|
| RMSE (median vs real) | 0.07248 | Moderate error relative to price level |
| MAE (median vs real) | 0.06696 | ~4.7% average absolute error |
| Coverage (5%–95%) | 97.8% | Slightly over-covering (too wide) |
| Real final price | 1.4150 | — |
| Simulated median final | 1.4884 | 5.18% too high |
| Final price error | -0.0734 | Model overestimated |

## What We Lacked / Problems

### 1. GBM Assumes Constant Parameters
GBM uses a single μ and σ estimated from Year 1. In reality, volatility changes over time (periods of calm vs turbulence). The model has no way to adapt.

### 2. Mean Reversion Is Ignored
USDCAD tends to revert toward a long-term mean. GBM treats price as a random walk with drift, so it projects a trending path when the actual pair was range-bound.

### 3. No Volatility Clustering
Real forex returns exhibit GARCH effects — high-volatility days cluster together. GBM assumes constant volatility, missing this structure entirely.

### 4. Fat Tails (Excess Kurtosis)
Year 1 kurtosis = 0.95 (excess), indicating heavier tails than normal. GBM's Gaussian shocks underestimate the probability of extreme moves.

### 5. No Jump / Regime-Change Modeling
Central bank decisions, geopolitical events, and sudden shifts in monetary policy cause discrete jumps. GBM is a diffusion model with no jump component.

### 6. Overly Wide Confidence Bands
The 5%–95% band at end of Year 2 spans roughly 1.34 to 1.65 — a ~23% range. This is too wide for practical risk management or trading signals.

## What To Do Next

### Immediate Improvements
- **GARCH(1,1) volatility**: Model time-varying volatility instead of constant σ
- **Mean-reverting models**: Ornstein-Uhlenbeck process or similar for forex
- **Regime-switching**: Detect bull/bear/calm/turbulent regimes and switch parameters

### More Advanced
- **Jump-diffusion (Merton model)**: Add a Poisson jump process for sudden moves
- **Local Volatility (Dupire)**: Derive σ from the implied volatility surface
- **Empirical bootstrap**: Resample historical returns directly instead of assuming GBM
- **Ensemble models**: Combine GBM with GARCH and regime-switching

### Evaluation Improvements
- **Backtesting framework**: Rolling-window calibration with out-of-sample evaluation
- **Diebold-Mariano test**: Statistical comparison of model forecasts
- **Proper scoring rules**: Log-likelihood, CRPS for distributional evaluation

## Project Structure

```
monte-carlo-usdcad/
├── mc_gbm_usdcad.py       # Main script (modular: load, fit, simulate, evaluate, plot)
├── usdcad1year.csv         # Year 1 hourly data (training)
├── usdcad2year.csv         # Year 2 hourly data (testing)
├── requirements.txt        # Python dependencies
├── README.md
└── output/
    ├── plot1_paths.png
    ├── plot2_fan.png
    └── plot3_histogram.png
```

## Usage

```bash
pip install -r requirements.txt
python mc_gbm_usdcad.py
```

Plots will be saved to `output/`. All results are reproducible (seed=42).

## Data

- **Source**: USDCAD=X (Yahoo Finance), hourly OHLCV
- **Resampled**: To daily (last close per calendar day)
- **File 1 (Year 1)**: 2023-09-24 to 2025-02-14 — 399 daily observations
- **File 2 (Year 2)**: 2023-09-24 to 2026-07-10 — 809 daily observations (Year 2 = last 409 days)
