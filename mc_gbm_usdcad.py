import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SIMS = 10000


def load_data(path1, path2):
    """Load two CSV files, skip ticker row, parse dates, resample to daily close."""
    def _load(path):
        df = pd.read_csv(path, skiprows=[1], parse_dates=["Datetime"])
        df = df.sort_values("Datetime").reset_index(drop=True)
        df = df.set_index("Datetime")
        df = df[["Close"]].dropna()
        df.columns = ["close"]
        return df

    df1 = _load(path1)
    df2 = _load(path2)

    # Daily resample: last close of each calendar day
    df1d = df1["close"].resample("1D").last().dropna()
    df2d = df2["close"].resample("1D").last().dropna()

    df1d.name = "close"
    df2d.name = "close"

    print(f"File1 (daily): {df1d.index[0].date()} to {df1d.index[-1].date()}  ({len(df1d)} days)")
    print(f"File2 (daily): {df2d.index[0].date()} to {df2d.index[-1].date()}  ({len(df2d)} days)")
    return df1d, df2d


def fit_gbm(prices):
    """Estimate GBM params from log-returns. Returns (mu, sigma, stats_dict)."""
    log_ret = np.log(prices.values[1:] / prices.values[:-1])
    mu_hat = np.mean(log_ret)
    sigma_hat = np.std(log_ret, ddof=1)
    info = {
        "n_days": len(log_ret),
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "skew": stats.skew(log_ret),
        "kurtosis": stats.kurtosis(log_ret),
        "min_ret": np.min(log_ret),
        "max_ret": np.max(log_ret),
    }
    return mu_hat, sigma_hat, info


def simulate_paths(S0, mu, sigma, n_days, n_sims):
    """Simulate GBM paths. Returns (n_sims x n_days+1) array including S0."""
    dt = 1.0
    paths = np.zeros((n_sims, n_days + 1))
    paths[:, 0] = S0
    drift = (mu - 0.5 * sigma ** 2) * dt
    diff = sigma * np.sqrt(dt)
    for t in range(1, n_days + 1):
        z = np.random.standard_normal(n_sims)
        paths[:, t] = paths[:, t - 1] * np.exp(drift + diff * z)
    return paths


def evaluate(real_prices, sim_paths):
    """Compute evaluation metrics."""
    n_days = len(real_prices) - 1
    sim_slice = sim_paths[:, 1 : n_days + 1]
    real_vals = real_prices.values[1 : n_days + 1]

    median_path = np.median(sim_slice, axis=0)
    mean_path = np.mean(sim_slice, axis=0)

    rmse_median = np.sqrt(np.mean((median_path - real_vals) ** 2))
    mae_median = np.mean(np.abs(median_path - real_vals))

    p5 = np.percentile(sim_slice, 5, axis=0)
    p95 = np.percentile(sim_slice, 95, axis=0)
    coverage = np.mean((real_vals >= p5) & (real_vals <= p95)) * 100

    p_end = np.percentile(sim_paths[:, -1], [5, 50, 95])
    real_end = real_vals[-1]
    median_end = p_end[1]
    error_end = real_end - median_end
    error_pct = (error_end / real_end) * 100

    metrics = {
        "RMSE_median": rmse_median,
        "MAE_median": mae_median,
        "coverage_5_95": coverage,
        "real_final": real_end,
        "median_final": median_end,
        "p5_final": p_end[0],
        "p95_final": p_end[2],
        "error_end_abs": error_end,
        "error_end_pct": error_pct,
    }
    return metrics, median_path, p5, p95


def plot_results(train_prices, real_test_prices, sim_paths, median_path, p5, p95, metrics):
    """Generate and save all plots."""
    test_dates = real_test_prices.index[1 : len(median_path) + 1]
    sim_slice = sim_paths[:, 1 : len(median_path) + 1]

    # ---- Plot 1: Real + 50 random paths + median ----
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(train_prices.index, train_prices.values, color="black", lw=1.2, label="Year 1 (train)")
    ax.plot(real_test_prices.index, real_test_prices.values, color="red", lw=2, label="Year 2 (real)")

    n_show = min(50, sim_paths.shape[0])
    idx_show = np.random.choice(sim_paths.shape[0], n_show, replace=False)
    for i in idx_show:
        full_path = np.concatenate(([train_prices.values[-1]], sim_paths[i, 1:]))
        full_dates = train_prices.index.append(test_dates)
        # Only plot from test start
        ax.plot(test_dates, sim_paths[i, 1 : len(test_dates) + 1],
                color="steelblue", alpha=0.08, lw=0.7)

    ax.plot(test_dates, median_path, color="orange", lw=2, ls="--", label="MC Median")
    ax.set_title("USDCAD: Year 1 + Monte Carlo Simulation vs Year 2 Real", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot1_paths.png"), dpi=150)
    plt.close(fig)
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'plot1_paths.png')}")

    # ---- Plot 2: Fan chart ----
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(train_prices.index, train_prices.values, color="black", lw=1.2, label="Year 1 (train)")
    ax.fill_between(test_dates, p5, p95, alpha=0.25, color="steelblue", label="5%-95% band")
    ax.plot(test_dates, median_path, color="orange", lw=2, ls="--", label="MC Median")
    ax.plot(real_test_prices.index, real_test_prices.values, color="red", lw=2, label="Year 2 (real)")
    ax.set_title("USDCAD: Fan Chart (5%-95% Confidence Band)", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot2_fan.png"), dpi=150)
    plt.close(fig)
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'plot2_fan.png')}")

    # ---- Plot 3: Histogram of final price ----
    fig, ax = plt.subplots(figsize=(10, 5))
    final_prices = sim_paths[:, -1]
    ax.hist(final_prices, bins=80, density=True, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(metrics["real_final"], color="red", lw=2, ls="--",
               label=f"Real final = {metrics['real_final']:.4f}")
    ax.axvline(metrics["median_final"], color="orange", lw=2, ls="--",
               label=f"Median sim = {metrics['median_final']:.4f}")
    ax.set_title("Distribution of Simulated Final Price (End of Year 2)", fontsize=13)
    ax.set_xlabel("Price")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "plot3_histogram.png"), dpi=150)
    plt.close(fig)
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'plot3_histogram.png')}")


def main():
    p1 = os.path.join(os.path.dirname(__file__), "usdcad1year.csv")
    p2 = os.path.join(os.path.dirname(__file__), "usdcad2year.csv")

    # Step 1: Load
    train_prices, full_prices = load_data(p1, p2)

    # Split: train = File1, test = File2 after File1 ends
    last_train_date = train_prices.index[-1]
    test_prices = full_prices[full_prices.index > last_train_date]
    print(f"\nTrain end: {last_train_date.date()}")
    print(f"Test period: {test_prices.index[0].date()} to {test_prices.index[-1].date()}  ({len(test_prices)} days)")

    # Step 2: Fit GBM on train
    mu, sigma, info = fit_gbm(train_prices)
    print(f"\n--- GBM Calibration (Year 1) ---")
    print(f"Trading days:  {info['n_days']}")
    print(f"mu_hat (daily): {info['mu_hat']:.6f}")
    print(f"sigma_hat (daily): {info['sigma_hat']:.6f}")
    print(f"skewness:  {info['skew']:.4f}")
    print(f"kurtosis:  {info['kurtosis']:.4f}")
    print(f"min log-ret: {info['min_ret']:.6f}")
    print(f"max log-ret: {info['max_ret']:.6f}")

    # Step 3: Monte Carlo
    S0 = train_prices.values[-1]
    n_days_test = len(test_prices)
    print(f"\n--- Monte Carlo Simulation ---")
    print(f"S0 = {S0:.4f}, horizon = {n_days_test} days, n_sims = {N_SIMS}")
    sim_paths = simulate_paths(S0, mu, sigma, n_days_test, N_SIMS)
    print(f"Simulated paths shape: {sim_paths.shape}")

    # Build test_prices from last train date + test period for alignment
    real_test_aligned = pd.concat([train_prices.tail(1), test_prices])

    # Step 4: Evaluate
    metrics, median_path, p5, p95 = evaluate(real_test_aligned, sim_paths)
    print(f"\n--- Evaluation Metrics ---")
    print(f"RMSE (median vs real): {metrics['RMSE_median']:.6f}")
    print(f"MAE  (median vs real): {metrics['MAE_median']:.6f}")
    print(f"Coverage (5%-95%):     {metrics['coverage_5_95']:.1f}%")
    print(f"Real final price:      {metrics['real_final']:.4f}")
    print(f"Median simulated:      {metrics['median_final']:.4f}")
    print(f"P5 simulated:          {metrics['p5_final']:.4f}")
    print(f"P95 simulated:         {metrics['p95_final']:.4f}")
    print(f"End error (abs):       {metrics['error_end_abs']:.4f}")
    print(f"End error (%):         {metrics['error_end_pct']:.2f}%")

    # Step 5: Plots
    print(f"\n--- Generating Plots ---")
    plot_results(train_prices, real_test_aligned, sim_paths, median_path, p5, p95, metrics)

    # Conclusion
    print(f"\n{'='*60}")
    print("CONCLUSION")
    print(f"{'='*60}")
    print(f"The GBM model was calibrated on ~{info['n_days']} daily returns from Year 1")
    print(f"(mu={mu:.6f}, sigma={sigma:.6f} per day).")
    print()
    print(f"Out-of-sample performance over {n_days_test} days:")
    print(f"  - RMSE: {metrics['RMSE_median']:.5f}")
    print(f"  - Coverage (5-95%): {metrics['coverage_5_95']:.1f}%")
    print(f"  - Final price error: {metrics['error_end_pct']:.2f}%")
    print()
    print("Key limitations of GBM for forex:")
    print("  1. GBM assumes constant mu and sigma (no regime changes).")
    print(f"  2. Year 1 kurtosis = {info['kurtosis']:.2f} (excess); real markets have fat tails.")
    print(f"  3. No volatility clustering captured (GARCH effects ignored).")
    print("  4. Skewness in returns is ignored (GBM produces symmetric log-returns).")
    print("  5. Jumps and structural breaks (e.g., central bank policy) are absent.")
    print("  6. For a mean-reverting pair like USDCAD, GBM may systematically miss")
    print("     the tendency to revert, leading to wide/missed bands.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
