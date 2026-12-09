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

    # Compare against full weekday calendar to surface ECB bank holidays / potential API gaps
    weekday_calendar = pd.bdate_range(df["rate_date"].min(), df["rate_date"].max())
    expected_weekdays = int(len(weekday_calendar))
    calendar_coverage_pct = round(100.0 * expected_days / expected_weekdays, 2) if expected_weekdays else 0.0

    return {
        "total_input_rows": int(len(df)),
        "duplicate_keys": duplicate_keys,
        "null_exchange_rates": null_rates,
        "non_positive_rates": non_positive,
        "expected_trading_days": int(expected_days),
        "expected_weekdays": expected_weekdays,
        "non_trading_weekdays_ecb_holidays": int(expected_weekdays - expected_days),
        "calendar_coverage_pct": calendar_coverage_pct,
        "missing_days_by_pair": missing_by_pair,
        "quality_passed": (
            duplicate_keys == 0
            and null_rates == 0
            and non_positive == 0
            and all(v == 0 for v in missing_by_pair.values())
        ),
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
    df["vol_ewma_30d_ann_pct"] = grouped["log_return"].transform(
        lambda s: s.ewm(span=30, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    )

    df["rolling_peak"] = grouped["exchange_rate"].cummax()
    df["drawdown_pct"] = ((df["exchange_rate"] / df["rolling_peak"]) - 1.0) * 100.0

    def compute_causal_zscore(series: pd.Series) -> pd.Series:
        """Compute strictly causal 60-day rolling Z-score (shifted 1 day to prevent lookahead bias)."""
        prior = series.shift(1)
        rolling_mean = prior.rolling(60, min_periods=20).mean()
        rolling_std = prior.rolling(60, min_periods=20).std(ddof=1)
        return (series - rolling_mean) / rolling_std.replace(0, np.nan)

    df["return_zscore"] = grouped["daily_return_pct"].transform(compute_causal_zscore)
    df["is_shock_day"] = df["return_zscore"].abs().ge(SHOCK_Z_THRESHOLD).fillna(False)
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
