import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PY_DIR = ROOT_DIR / "python"
PROC_DIR = ROOT_DIR / "data" / "processed"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validate_raw_data_detects_duplicates_and_non_positive():
    mod = _load_module("fx_etl", PY_DIR / "02_data_quality_etl.py")
    dates = pd.bdate_range("2025-01-01", periods=5)
    df_ok = pd.DataFrame(
        {
            "rate_date": list(dates) * 2,
            "currency_pair": ["EUR/USD"] * 5 + ["EUR/BRL"] * 5,
            "exchange_rate": [1.1] * 5 + [6.0] * 5,
        }
    )
    report_ok = mod.validate_raw_data(df_ok)
    assert report_ok["quality_passed"] is True
    assert report_ok["duplicate_keys"] == 0

    df_bad = pd.concat([df_ok, df_ok.iloc[[0]]], ignore_index=True)
    df_bad.loc[1, "exchange_rate"] = -1.0
    report_bad = mod.validate_raw_data(df_bad)
    assert report_bad["quality_passed"] is False
    assert report_bad["duplicate_keys"] == 1
    assert report_bad["non_positive_rates"] == 1


def test_causal_zscore_has_no_lookahead_bias():
    mod = _load_module("fx_etl", PY_DIR / "02_data_quality_etl.py")
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=80)
    rates = 5.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=80)))

    df_base = pd.DataFrame(
        {"rate_date": dates, "currency_pair": "EUR/BRL", "exchange_rate": rates}
    )
    df_future_shock = df_base.copy()
    df_future_shock.loc[75:, "exchange_rate"] *= 1.8

    res_base = mod.engineer_fx_features(df_base)
    res_future = mod.engineer_fx_features(df_future_shock)

    # All z-scores and shock flags up to index 74 must be identical regardless of future shock
    pd.testing.assert_series_equal(
        res_base.loc[:74, "return_zscore"],
        res_future.loc[:74, "return_zscore"],
    )
    pd.testing.assert_series_equal(
        res_base.loc[:74, "is_shock_day"],
        res_future.loc[:74, "is_shock_day"],
    )
    assert "vol_ewma_30d_ann_pct" in res_base.columns


def test_processed_quality_report_passed():
    report = json.loads((PROC_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    assert report["quality_passed"] is True
    assert report["expected_trading_days"] == 753
