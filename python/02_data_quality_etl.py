"""Validate FX data quality and engineer rolling volatility and return features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "fx_rates_raw.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TRADING_DAYS_PER_YEAR = 252
SHOCK_Z_THRESHOLD = 2.5


def validate_raw_data(df: pd.DataFrame) -> dict:
    """Run schema, completeness, duplicate, and range checks on raw FX quotes."""
    duplicate_keys = int(df.duplicated(subset=["rate_date", "currency_pair"]).sum())
    null_rates = int(df["exchange_rate"].isna().sum())
    non_positive = int((df["exchange_rate"] <= 0).sum())

    pair_counts = df.groupby("currency_pair")["rate_date"].nunique().to_dict()
    expected_days = max(pair_counts.values())
    missing_by_pair = {pair: int(expected_days - count) for pair, count in pair_counts.items()}

    return {
        "total_input_rows": int(len(df)),
        "duplicate_keys": duplicate_keys,
        "null_exchange_rates": null_rates,
        "non_positive_rates": non_positive,
        "expected_trading_days": int(expected_days),
        "missing_days_by_pair": missing_by_pair,
        "quality_passed": duplicate_keys == 0 and null_rates == 0 and non_positive == 0,
    }


def engineer_fx_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute returns, rolling volatility, moving averages, drawdowns, and shock flags."""
    df = df.sort_values(["currency_pair", "rate_date"]).copy()
    grouped = df.groupby("currency_pair", group_keys=False)

    df["daily_return_pct"] = grouped["exchange_rate"].pct_change() * 100.0
    df["log_return"] = grouped["exchange_rate"].transform(lambda s: np.log(s / s.shift(1)))

    df["ma_30d"] = grouped["exchange_rate"].transform(lambda s: s.rolling(30, min_periods=10).mean())
    df["ma_90d"] = grouped["exchange_rate"].transform(lambda s: s.rolling(90, min_periods=30).mean())

    df["vol_30d_ann_pct"] = grouped["log_return"].transform(
        lambda s: s.rolling(30, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    )

    df["rolling_peak"] = grouped["exchange_rate"].cummax()
    df["drawdown_pct"] = ((df["exchange_rate"] / df["rolling_peak"]) - 1.0) * 100.0

    def compute_zscore(series: pd.Series) -> pd.Series:
        mean = series.mean()
        std = series.std(ddof=1)
        return (series - mean) / std if std > 0 else pd.Series(0.0, index=series.index)

    df["return_zscore"] = grouped["daily_return_pct"].transform(compute_zscore)
    df["is_shock_day"] = df["return_zscore"].abs() >= SHOCK_Z_THRESHOLD
    df["year_month"] = df["rate_date"].dt.strftime("%m/%Y")
    df["year"] = df["rate_date"].dt.year

    return df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_raw = pd.read_csv(RAW_CSV, parse_dates=["rate_date"])

    quality_report = validate_raw_data(df_raw)
    if not quality_report["quality_passed"]:
        raise ValueError(f"Data quality gate failed: {quality_report}")

    df_clean = df_raw.drop_duplicates(subset=["rate_date", "currency_pair"]).copy()
    df_enriched = engineer_fx_features(df_clean)

    df_enriched.to_csv(PROCESSED_DIR / "fx_rates_enriched.csv", index=False)
    (PROCESSED_DIR / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2),
        encoding="utf-8",
    )

    shocks = int(df_enriched["is_shock_day"].sum())
    print(f"ETL complete: {len(df_enriched)} rows enriched, {shocks} shock days flagged (|z| >= {SHOCK_Z_THRESHOLD}).")


if __name__ == "__main__":
    main()
