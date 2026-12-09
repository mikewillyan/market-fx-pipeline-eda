<p align="right">
  <a href="README.md">English</a> | <b>Português</b>
</p>

# Pipeline Automatizado de Mercado Cambial (FX) & EDA Estatística (`Python` • `REST API`)

Pipeline ponta a ponta de engenharia de dados e análise estatística em Python desenvolvido para **Tesouraria e Gestão de Risco Cambial (FX)**. O pipeline automatiza a ingestão diária das taxas de referência do **Banco Central Europeu (ECB)** via **Frankfurter REST API**, aplica validações automáticas de qualidade de dados, calcula métricas móveis de volatilidade e drawdown e quantifica o risco entre moedas ao longo de **753 pregões** (`12/2023` – `12/2026`).

---

## Problema de Negócio

Mesas de Tesouraria e FinTechs com operações internacionais entre Europa (`EUR`, `GBP`, `CHF`), Américas (`USD`, `BRL`) e Ásia (`JPY`) enfrentam exposição cambial assimétrica. Sem ingestão automatizada e perfilamento quantitativo de risco:
- Equipes de tesouraria dependem de planilhas manuais para acompanhar oscilações diárias.
- Corredores emergentes (`EUR/BRL`) costumam ser precificados com margens fixas, ignorando mudanças de regime de volatilidade.
- Estratégias de hedge ignoram a matriz de correlação dos retornos diários, desperdiçando diversificação natural de portfólio.

---

## Arquitetura do Pipeline & Quality Gate

| Etapa | Script | Responsabilidade | Saída |
| :--- | :--- | :--- | :--- |
| **1. Ingestão API** | [`01_api_ingestion.py`](python/01_api_ingestion.py) | Consulta cotações históricas diárias do ECB (`--start`/`--end`, padrão até hoje) com retry/backoff e normaliza o payload JSON | `data/raw/fx_rates_raw.csv` (`3.765` linhas) |
| **2. Qualidade & ETL** | [`02_data_quality_etl.py`](python/02_data_quality_etl.py) | Valida schema, duplicatas, nulos, taxas não positivas e cobertura de dias úteis; gera retornos, médias móveis, volatilidade 30d móvel/EWMA, drawdown e flags de choque (Z-score causal 60d) | `data/processed/fx_rates_enriched.csv` |
| **3. EDA Estatística** | [`03_statistical_eda.py`](python/03_statistical_eda.py) | Calcula volatilidade anualizada, VaR diário (95%), drawdown máximo, regimes mensais e matriz de correlação | `data/processed/summary_metrics.csv` |
| **4. Walkthrough Visual** | [`04_fx_eda_walkthrough.ipynb`](python/04_fx_eda_walkthrough.ipynb) | Notebook passo a passo documentando ingestão, Quality Gate, features, gráficos e síntese para tesouraria | Notebook executado com saídas e gráficos inline |

**Relatório Automático de Qualidade (`data_quality_report.json`):** `3.765` linhas de entrada • `753` dias úteis por par (`97,92%` de cobertura de dias úteis; `16` feriados ECB) • `0` chaves duplicadas • `0` valores nulos ou não positivos • `0` dias ausentes entre pares (`quality_passed: true`).

---

## Principais Descobertas & Recomendações

### Resumo Executivo de Risco (`12/2023` – `12/2026`)

| Par Cambial | Taxa Inicial | Taxa Final | Retorno Acumulado | Volatilidade Anualizada | VaR Diário (95%) | Drawdown Máximo | Dias de Choque ($\|z\| \ge 2.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EUR/BRL`** | `5.3618` | `6.1893` | `+15.43%` | **`13.76%`** | `-1.07%` | **`-16.53%`** | `26` |
| `EUR/JPY` | `156.3300` | `175.3800` | `+12.19%` | `8.17%` | `-0.83%` | `-11.25%` | `16` |
| `EUR/USD` | `1.1050` | `1.0880` | `-1.54%` | `6.60%` | `-0.62%` | `-9.80%` | `20` |
| `EUR/CHF` | `0.9260` | `0.9303` | `+0.46%` | `4.79%` | `-0.48%` | `-9.23%` | `22` |
| `EUR/GBP` | `0.8690` | `0.8339` | `-4.04%` | `4.02%` | `-0.37%` | `-5.84%` | `21` |

> **Notas Metodológicas:** (1) `12/2023` refere-se à cotação-base de `2023-12-29` retornada pelo ECB antes do feriado de `2024-01-01`; por isso, as séries mensais de retorno e volatilidade iniciam em `01/2024`. (2) O **Drawdown Máximo** mede a queda do `EUR` frente à moeda cotada. (3) Os **Dias de Choque** usam Z-score móvel causal de 60 dias deslocado (`|z| >= 2.5`) para evitar *lookahead bias*.

---

### 1. `EUR/BRL` Apresenta 3,4× Mais Volatilidade que `EUR/GBP`

![Ranking de Volatilidade](assets/chart_01_volatility_ranking.png)

- **Descoberta:** O par `EUR/BRL` registra **`13,76%` de volatilidade anualizada** — quase o **dobro** da média dos 5 pares (`7,47%`), **2,1×** a de `EUR/USD` (`6,60%`) e **3,4×** a de `EUR/GBP` (`4,02%`). Seu VaR diário de 95% (`-1,07%`) e drawdown máximo (`-16,53%`) evidenciam risco de cauda significativamente superior.
- **Ação Recomendada:** Substituir spreads cambiais fixos por **faixas dinâmicas baseadas em volatilidade**, dimensionando o buffer de `EUR/BRL` em ~2–3× o aplicado aos corredores G10.

<details>
<summary>Ver implementação em Python — Métricas de Risco e Cauda (03_statistical_eda.py)</summary>

```python
log_ret = grp["log_return"].dropna()
ann_vol_pct = log_ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
var_95_daily_pct = np.percentile(grp["daily_return_pct"].dropna(), 5)
max_drawdown_pct = grp["drawdown_pct"].min()
shock_days = int(grp["is_shock_day"].sum())
```

</details>

---

### 2. Picos de Volatilidade Concentram-se em `EUR/BRL` (Pico de `43,4%` em `10/2026`)

![Regime Mensal de Volatilidade](assets/chart_02_monthly_volatility_regime.png)

- **Descoberta:** Enquanto os pares G10 (`EUR/GBP`, `EUR/CHF`, `EUR/USD`, `EUR/JPY`) permaneceram majoritariamente abaixo de `15%` ao ano, o `EUR/BRL` sofreu picos abruptos de regime — com destaque para **`25,08%` em `04/2025`** e **`43,37%` em `10/2026`** (mais de 3× sua média histórica).
- **Ação Recomendada:** Automatizar alertas diários no pipeline ETL sobre a volatilidade móvel de 30 dias para reduzir limites de exposição intradia sempre que o `EUR/BRL` ultrapassar `20%` ao ano.

<details>
<summary>Ver implementação em Python — Volatilidade Móvel & Detecção de Choques (02_data_quality_etl.py)</summary>

```python
df["log_return"] = grouped["exchange_rate"].transform(lambda s: np.log(s / s.shift(1)))
df["vol_30d_ann_pct"] = grouped["log_return"].transform(
    lambda s: s.rolling(30, min_periods=15).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
)
df["is_shock_day"] = df["return_zscore"].abs() >= 2.5
```

</details>

---

### 3. `EUR/BRL` É Descorrelacionado dos Pares Defensivos (`EUR/CHF` & `EUR/JPY`)

![Correlação de Retornos Diários](assets/chart_03_return_correlation.png)

- **Descoberta:** `EUR/CHF` e `EUR/JPY` apresentam a maior correlação positiva de retornos diários (`r = +0,48`), enquanto `EUR/BRL` é praticamente descorrelacionado ou levemente negativo frente a `EUR/CHF` (`r = -0,07`) e `EUR/JPY` (`r = -0,03`).
- **Ação Recomendada:** Utilizar posições de liquidez em `CHF` e `JPY` como diversificadores naturais de portfólio, em vez de depender exclusivamente de `USD` (`r = +0,20` com `EUR/BRL`), ao balancear exposição Europa–Brasil.

<details>
<summary>Ver implementação em Python — Matriz de Correlação (03_statistical_eda.py)</summary>

```python
def compute_return_correlations(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot(index="rate_date", columns="currency_pair", values="daily_return_pct")
    return pivot.corr().round(3)
```

</details>

---

## Como Reproduzir

```bash
pip install -r requirements.txt
python python/01_api_ingestion.py
python python/02_data_quality_etl.py
python python/03_statistical_eda.py

# Opcional: abrir o walkthrough interativo passo a passo
jupyter notebook python/04_fx_eda_walkthrough.ipynb
```

---

## Estrutura do Repositório

```text
market-fx-pipeline-eda/
├── assets/
│   ├── chart_01_volatility_ranking.png
│   ├── chart_02_monthly_volatility_regime.png
│   └── chart_03_return_correlation.png
├── data/
│   ├── raw/          # Metadados JSON da API & cotações normalizadas do ECB
│   └── processed/    # Séries enriquecidas, relatório de QA e sumários de EDA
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

**Autor:** [Mike Willyan](https://github.com/mikewillyan) • Analista de Dados & BI
