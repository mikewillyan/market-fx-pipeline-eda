<p align="right">
  <b>English</b> | <a href="README.pt.md">Português</a>
</p>

# Automated FX Market Pipeline & Statistical EDA (`Python` • `REST API`)

An end-to-end Python data engineering and statistical analysis pipeline built for cross-border **Treasury & FX Risk Management**. The pipeline automates daily ingestion of **European Central Bank (ECB)** reference exchange rates via the **Frankfurter REST API**, enforces automated data quality gates, engineers rolling volatility and drawdown features, and quantifies cross-currency risk across **753 trading days** (`12/2023` – `12/2026`).

---

## Business Problem

Cross-border FinTech and Private Banking desks operating across Europe (`EUR`, `GBP`, `CHF`), the Americas (`USD`, `BRL`), and Asia (`JPY`) face asymmetric currency exposure. Without automated FX ingestion and quantitative risk profiling:
- Treasury teams rely on manual spreadsheets to track daily exchange rate shifts.
- Emerging-market corridors (`EUR/BRL`) are often priced with flat risk buffers rather than regime-aware volatility thresholds.
- Portfolio hedging ignores cross-currency return correlations, missing natural diversification opportunities.

---

## Pipeline Architecture & Data Quality Gate

| Stage | Script | Responsibility | Output |
| :--- | :--- | :--- | :--- |
| **1. API Ingestion** | [`01_api_ingestion.py`](python/01_api_ingestion.py) | Fetches historical ECB daily FX quotes (`--start`/`--end`, defaulting to today) with retry/backoff and flattens JSON payloads | `data/raw/fx_rates_raw.csv` (`3,765` rows) |
| **2. Quality & ETL** | [`02_data_quality_etl.py`](python/02_data_quality_etl.py) | Validates schema, duplicates, nulls, non-positive rates, and weekday calendar coverage; engineers returns, MAs, 30d rolling/EWMA volatility, drawdowns, and causal 60d Z-score shock flags | `data/processed/fx_rates_enriched.csv` |
| **3. Statistical EDA** | [`03_statistical_eda.py`](python/03_statistical_eda.py) | Computes annualized volatility, 95% daily VaR, max drawdown, monthly regimes, and daily return correlation matrix | `data/processed/summary_metrics.csv` |
| **4. Visual Walkthrough** | [`04_fx_eda_walkthrough.ipynb`](python/04_fx_eda_walkthrough.ipynb) | Step-by-step notebook explaining ingestion, Quality Gate, engineered features, inline charts, and treasury takeaways | Executed notebook with inline tables & charts |

**Automated Data Quality Report (`data_quality_report.json`):** `3,765` input rows • `753` trading days per pair (`97.92%` weekday coverage; `16` ECB bank holidays) • `0` duplicate keys • `0` null or non-positive rates • `0` missing pair days (`quality_passed: true`).

---

## Key Analytical Findings & Recommendations

### Executive Risk Summary (`12/2023` – `12/2026`)

| Currency Pair | Start Rate | End Rate | Cumulative Return | Annualized Volatility | Daily VaR (95%) | Max Drawdown | Shock Days ($\|z\| \ge 2.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EUR/BRL`** | `5.3618` | `6.1893` | `+15.43%` | **`13.76%`** | `-1.07%` | **`-16.53%`** | `26` |
| `EUR/JPY` | `156.3300` | `175.3800` | `+12.19%` | `8.17%` | `-0.83%` | `-11.25%` | `16` |
| `EUR/USD` | `1.1050` | `1.0880` | `-1.54%` | `6.60%` | `-0.62%` | `-9.80%` | `20` |
| `EUR/CHF` | `0.9260` | `0.9303` | `+0.46%` | `4.79%` | `-0.48%` | `-9.23%` | `22` |
| `EUR/GBP` | `0.8690` | `0.8339` | `-4.04%` | `4.02%` | `-0.37%` | `-5.84%` | `21` |

> **Methodological Notes:** (1) `12/2023` reflects the `2023-12-29` base quote returned by ECB before the `2024-01-01` holiday, so monthly return/volatility series start in `01/2024`. (2) **Max Drawdown** measures peak-to-trough decline of `EUR` against the quote currency. (3) **Shock Days** use a strictly causal 60-day shifted rolling Z-score (`|z| >= 2.5`) to prevent lookahead bias.

---

### 1. `EUR/BRL` Carries 3.4× the Volatility of `EUR/GBP`

![Volatility Ranking](assets/chart_01_volatility_ranking.png)

- **Finding:** `EUR/BRL` exhibits **`13.76%` annualized volatility** — nearly **double** the 5-pair average (`7.47%`), **2.1×** `EUR/USD` (`6.60%`), and **3.4×** `EUR/GBP` (`4.02%`). Its 95% daily VaR (`-1.07%`) and max drawdown (`-16.53%`) confirm significantly heavier tail risk.
- **Recommended Action:** Replace flat cross-border FX spread markups with **volatility-tiered pricing buffers** (`EUR/BRL` buffer sized at ~2–3× G10 corridors).

<details>
<summary>View Python implementation — Risk & Tail-Event Metrics (03_statistical_eda.py)</summary>

```python
log_ret = grp["log_return"].dropna()
ann_vol_pct = log_ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
var_95_daily_pct = np.percentile(grp["daily_return_pct"].dropna(), 5)
max_drawdown_pct = grp["drawdown_pct"].min()
shock_days = int(grp["is_shock_day"].sum())
```

</details>

---

### 2. Volatility Spikes Are Concentrated in `EUR/BRL` (`43.4%` Peak in `10/2026`)

![Monthly Volatility Regime](assets/chart_02_monthly_volatility_regime.png)

- **Finding:** While G10 pairs (`EUR/GBP`, `EUR/CHF`, `EUR/USD`, `EUR/JPY`) remained mostly below `15%` annualized volatility, `EUR/BRL` experienced sharp regime spikes — notably **`25.08%` in `04/2025`** and **`43.37%` in `10/2026`** (more than 3× its full-period average).
- **Recommended Action:** Automate daily `30d` rolling volatility alerts in the ETL pipeline so Treasury desks tighten intraday settlement limits whenever `EUR/BRL` crosses `20%` annualized volatility.

<details>
<summary>View Python implementation — Rolling Volatility & Shock Detection (02_data_quality_etl.py)</summary>

```python
df["log_return"] = grouped["exchange_rate"].transform(lambda s: np.log(s / s.shift(1)))
df["vol_30d_ann_pct"] = grouped["log_return"].transform(
    lambda s: s.rolling(30, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
)
df["is_shock_day"] = df["return_zscore"].abs() >= 2.5
```

</details>

---

### 3. `EUR/BRL` Is Uncorrelated With Safe-Haven Corridors (`EUR/CHF` & `EUR/JPY`)

![Daily Return Correlation](assets/chart_03_return_correlation.png)

- **Finding:** `EUR/CHF` and `EUR/JPY` show the strongest positive daily return co-movement (`r = +0.48`), whereas `EUR/BRL` is virtually uncorrelated or slightly negative against both `EUR/CHF` (`r = -0.07`) and `EUR/JPY` (`r = -0.03`).
- **Recommended Action:** Use `CHF` and `JPY` liquidity positions as natural portfolio diversifiers rather than relying solely on `USD` (`r = +0.20` with `EUR/BRL`) when balancing European–Brazilian FX exposure.

<details>
<summary>View Python implementation — Daily Return Correlation Matrix (03_statistical_eda.py)</summary>

```python
def compute_return_correlations(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot(index="rate_date", columns="currency_pair", values="daily_return_pct")
    return pivot.corr().round(3)
```

</details>

---

## How to Reproduce

```bash
pip install -r requirements.txt
python python/01_api_ingestion.py
python python/02_data_quality_etl.py
python python/03_statistical_eda.py

# Optional: open the interactive step-by-step walkthrough
jupyter notebook python/04_fx_eda_walkthrough.ipynb
```

---

## Repository Structure

```text
market-fx-pipeline-eda/
├── assets/
│   ├── chart_01_volatility_ranking.png
│   ├── chart_02_monthly_volatility_regime.png
│   └── chart_03_return_correlation.png
├── data/
│   ├── raw/          # API JSON metadata & normalized ECB quotes
│   └── processed/    # Enriched time series, QA report, and EDA summaries
├── python/
│   ├── 01_api_ingestion.py
│   ├── 02_data_quality_etl.py
│   ├── 03_statistical_eda.py
│   └── 04_fx_eda_walkthrough.ipynb
├── requirements.txt
├── README.md
└── README.pt.md
```

---

**Author:** [Mike Willyan](https://github.com/mikewillyan) • BI & Data Analyst
