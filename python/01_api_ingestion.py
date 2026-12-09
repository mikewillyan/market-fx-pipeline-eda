"""Fetch historical daily ECB reference FX rates from the Frankfurter REST API."""

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

import pandas as pd

API_BASE_URL = "https://api.frankfurter.app"
BASE_CURRENCY = "EUR"
TARGET_CURRENCIES = ("USD", "BRL", "GBP", "CHF", "JPY")
DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = date.today().isoformat()

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"


def fetch_fx_series(
    start_date: str,
    end_date: str,
    base: str = BASE_CURRENCY,
    targets: tuple[str, ...] = TARGET_CURRENCIES,
    retries: int = 3,
    timeout: int = 30,
) -> dict:
    """Request historical daily FX rates with exponential backoff on transient failures."""
    symbols = ",".join(targets)
    url = f"{API_BASE_URL}/{start_date}..{end_date}?from={base}&to={symbols}"

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "market-fx-pipeline-eda/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to fetch FX data after {retries} attempts: {exc}") from exc
            time.sleep(2 ** (attempt - 1))

    raise RuntimeError("Unreachable retry loop termination")


def normalize_payload(payload: dict, ingested_at: str) -> pd.DataFrame:
    """Flatten nested date->currency dictionary into a tidy long-format DataFrame."""
    records = []
    base = payload["base"]
    for rate_date, quotes in payload.get("rates", {}).items():
        for target_currency, exchange_rate in quotes.items():
            records.append(
                {
                    "rate_date": rate_date,
                    "base_currency": base,
                    "target_currency": target_currency,
                    "currency_pair": f"{base}/{target_currency}",
                    "exchange_rate": float(exchange_rate),
                    "ingested_at_utc": ingested_at,
                }
            )

    df = pd.DataFrame(records)
    df["rate_date"] = pd.to_datetime(df["rate_date"])
    return df.sort_values(["currency_pair", "rate_date"]).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI date range overrides."""
    parser = argparse.ArgumentParser(description="Ingest ECB FX reference rates from Frankfurter API.")
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help="End date (YYYY-MM-DD)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ingested_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = fetch_fx_series(args.start, args.end)
    df = normalize_payload(payload, ingested_at)

    output_csv = RAW_DIR / "fx_rates_raw.csv"
    df.to_csv(output_csv, index=False)

    metadata = {
        "source": "Frankfurter API (European Central Bank reference rates)",
        "base_currency": payload["base"],
        "requested_start": args.start,
        "requested_end": args.end,
        "actual_min_date": df["rate_date"].min().strftime("%Y-%m-%d"),
        "actual_max_date": df["rate_date"].max().strftime("%Y-%m-%d"),
        "trading_days": int(df["rate_date"].nunique()),
        "total_rows": int(len(df)),
        "currency_pairs": sorted(df["currency_pair"].unique().tolist()),
        "ingested_at_utc": ingested_at,
    }
    (RAW_DIR / "api_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"Ingested {metadata['total_rows']} rows across {metadata['trading_days']} "
        f"trading days ({metadata['actual_min_date']} to {metadata['actual_max_date']})."
    )


if __name__ == "__main__":
    main()
