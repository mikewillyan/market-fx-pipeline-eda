"""Run statistical exploratory data analysis on enriched FX series."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ENRICHED_CSV = PROCESSED_DIR / "fx_rates_enriched.csv"

TRADING_DAYS_PER_YEAR = 252


def summarize_currency_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Compute risk, return, drawdown, and tail-event KPIs per currency pair."""
    rows = []
    for pair, grp in df.groupby("currency_pair"):
        grp = grp.sort_values("rate_date")
        start_rate = grp["exchange_rate"].iloc[0]
        end_rate = grp["exchange_rate"].iloc[-1]
        cumulative_return_pct = ((end_rate / start_rate) - 1.0) * 100.0

        log_ret = grp["log_return"].dropna()
        ann_vol_pct = log_ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        ann_return_pct = log_ret.mean() * TRADING_DAYS_PER_YEAR * 100.0
        var_95_daily_pct = np.percentile(grp["daily_return_pct"].dropna(), 5)
        max_drawdown_pct = grp["drawdown_pct"].min()
        shock_days = int(grp["is_shock_day"].sum())

        rows.append(
            {
                "currency_pair": pair,
                "start_rate": round(float(start_rate), 4),
                "end_rate": round(float(end_rate), 4),
                "min_rate": round(float(grp["exchange_rate"].min()), 4),
                "max_rate": round(float(grp["exchange_rate"].max()), 4),
                "cumulative_return_pct": round(float(cumulative_return_pct), 2),
                "annualized_return_pct": round(float(ann_return_pct), 2),
                "annualized_volatility_pct": round(float(ann_vol_pct), 2),
                "daily_var_95_pct": round(float(var_95_daily_pct), 2),
                "max_drawdown_pct": round(float(max_drawdown_pct), 2),
                "shock_days": shock_days,
            }
        )

    return pd.DataFrame(rows).sort_values("annualized_volatility_pct", ascending=False)


def compute_return_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix of daily FX percentage returns."""
    pivot = df.pivot(index="rate_date", columns="currency_pair", values="daily_return_pct")
    return pivot.corr().round(3)


def compute_monthly_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate annualized realized volatility by month and currency pair."""
    monthly = (
        df.dropna(subset=["log_return"])
        .assign(month_start=lambda x: x["rate_date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["month_start", "year_month", "currency_pair"], as_index=False)["log_return"]
        .std(ddof=1)
    )
    monthly["ann_volatility_pct"] = (monthly["log_return"] * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0).round(2)
    return monthly.drop(columns=["log_return"]).sort_values(["month_start", "currency_pair"])


def main() -> None:
    df = pd.read_csv(ENRICHED_CSV, parse_dates=["rate_date"])

    summary = summarize_currency_pairs(df)
    corr = compute_return_correlations(df)
    monthly_vol = compute_monthly_volatility(df)

    summary.to_csv(PROCESSED_DIR / "summary_metrics.csv", index=False)
    corr.to_csv(PROCESSED_DIR / "correlation_matrix.csv")
    monthly_vol.to_csv(PROCESSED_DIR / "monthly_volatility.csv", index=False)

    print("=== FX Summary Metrics ===")
    print(summary.to_string(index=False))
    print("\n=== Daily Return Correlation Matrix ===")
    print(corr.to_string())


if __name__ == "__main__":
    main()
