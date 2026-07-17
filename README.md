# Time-Series Forecasting of German Electricity Load

Forecasting German national electricity load (2015 – October 2020) with a
progression of models — from naive benchmarks to SARIMA / SARIMAX, a
feature-based gradient-boosting regressor, and an LSTM — evaluated on a common
two-year (104-week) hold-out.

> Coursework for **7PAM2016 — Advanced Research Topics**. Single, reproducible
> notebook: `notebook.ipynb`.

---

## Overview

The project builds and compares eight forecasting approaches on a single
canonical train/test split so their error metrics are directly comparable. The
central question is whether more sophisticated models provide a *meaningful*
improvement over a strong seasonal-naive benchmark at a long forecast horizon.

Headline result: at a 104-week horizon the weekly models beat seasonal naive
only marginally, which is itself the most interesting finding and is analysed in
the accompanying report.

---

## Results

Accuracy on the 104-week hold-out (weekly models) and the hourly one-step LSTM.

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | Skill vs SN |
|---|---:|---:|---:|---:|
| LSTM (hourly, 1-step)\* | 1060.2 | 800.6 | 1.48 | +0.647 |
| Gradient Boosting | 2862.9 | 2222.3 | 4.25 | +0.048 |
| SARIMA (Fourier) | 2930.9 | 2202.9 | 4.14 | +0.025 |
| SARIMAX (+temperature) | 2954.9 | 2243.5 | 4.21 | +0.017 |
| Seasonal Naive | 3005.8 | 2317.0 | 4.41 | 0.000 |
| Mean | 4394.7 | 3782.6 | 6.96 | −0.462 |
| Naive | 4455.8 | 3778.3 | 6.78 | −0.482 |
| Drift | 5118.7 | 4342.9 | 8.05 | −0.703 |

`Skill vs SN` = `1 − RMSE_model / RMSE_seasonal_naive` (positive means it beats
the benchmark).

> \* The LSTM row is an **hourly one-step-ahead** evaluation and is **not
> directly comparable** to the weekly 104-step-ahead models — it solves an
> easier task. See the report for discussion.

---

## Data

The two source files are **not committed** to this repository. Download them and
place them in the location described under *Running*.

| Dataset | Source | Notes |
|---|---|---|
| Electricity load | [Open Power System Data — time series](https://data.open-power-system-data.org/time_series/) | 60-min single-index CSV; column `DE_load_actual_entsoe_transparency` (total German load). |
| Temperature | [Open-Meteo Archive API](https://open-meteo.com/en/docs/historical-weather-api) | Berlin (52.55 °N, 13.41 °E), hourly 2-m temperature. |
| Public holidays | [`holidays`](https://pypi.org/project/holidays/) (PyPI) | German nationwide holidays generated in-code; no file needed. |

---

## Method

**Pipeline (single notebook, run top to bottom):**

1. **Ingestion & preparation** — parse timestamps, clip to the study window,
   repair the single gap, resample to weekly and daily means (load is
   instantaneous power in MW, so aggregation uses the mean, not the sum).
2. **EDA & stationarity** — STL decomposition, ACF/PACF, and ADF + KPSS tests.
3. **Split & evaluation harness** — last 104 weeks held out; one shared
   `evaluate()` returning RMSE, MAE, MAPE and a seasonal-naive skill score.
4. **Benchmarks** — Mean, Naive, Seasonal Naive, Drift.
5. **SARIMA** — annual seasonality (period 52) is modelled with **Fourier terms
   as exogenous regressors** plus a non-seasonal ARIMA, avoiding the intractable
   `seasonal_order` search at s = 52; parameters chosen by an AIC grid search
   over p, q ∈ [0, 6], d ∈ [0, 2]. Residuals checked with Ljung-Box.
6. **Covariates** — weekly temperature, heating/cooling degree-days, holiday
   flags, and calendar/Fourier features.
7. **SARIMAX** — SARIMA plus temperature as an exogenous variable (a
   conditional/explanatory forecast, since observed test-period temperature is
   used).
8. **Feature-based regression** — Gradient Boosting with **recursive multi-step
   forecasting**: test-period load lags come from the model's own predictions,
   never from actuals, preventing leakage.
9. **LSTM** — hourly data, one-week lookback, a small units search, one-step-
   ahead evaluation across the two-year test window.
10. **Consolidation** — combined metrics table and forecast plots.

**Reproducibility.** All random seeds are fixed. Every step except the LSTM is
deterministic; the LSTM is close but not bit-identical across runs because GPU
training is not fully deterministic.

---

## Repository structure

```
.
├── notebook.ipynb          # end-to-end pipeline (Parts 1–7)
├── report.pdf              # written report (Part 8)
├── README.md               # project documentation
├── requirements.txt        # dependencies
└── results/                # plots + results_table.csv (generated on run)
```

> The `LICENSE` file is added directly on GitHub (MIT template), so it is not
> listed among the files you upload.

---

## Running

### Option A — Kaggle (as developed)

1. Upload the two CSVs as a Kaggle Dataset (any name); they mount under
   `/kaggle/input/…`.
2. Attach the dataset to the notebook and enable **GPU** (Settings →
   Accelerator) for the LSTM.
3. **Run All** (or *Restart & Run All* for a clean pass).

The first cell auto-detects the data folder and prints whether each file was
found — no path editing required.

### Option B — Local / Colab

```bash
git clone <your-repo-url>
cd <repo>
pip install -r requirements.txt
```

Place `time_series_60min_singleindex.csv` and the `open-meteo-*.csv` file in the
project root (or edit `CFG.DATA_DIR` in the first cell), then run the notebook
top to bottom. A GPU is recommended for the LSTM but not required.

---

## Configuration

Key settings live in the `CFG` block at the top of the notebook:

| Setting | Default | Purpose |
|---|---|---|
| `HORIZON_W` | 104 | Weekly hold-out length (2 years). |
| `SEASON_W` | 52 | Weekly seasonal period. |
| `FOURIER_K` | 3 | Fourier harmonic pairs for the annual cycle. |
| `SARIMA_FAST` | `False` | `False` = full p, q ∈ [0, 6] grid; `True` = quick re-runs. |
| `LSTM_LOOKBACK` | 168 | Hours of history per LSTM window. |
| `LSTM_EPOCHS` | 15 | Max epochs (early stopping applied). |

---

## Requirements

```
numpy
pandas
matplotlib
scipy
statsmodels
scikit-learn
holidays
tensorflow
```

Developed on Python 3.10+. Pin exact versions in `requirements.txt` to reproduce
the reported numbers precisely.

---

## Limitations & future work

- A single hold-out gives one noisy error estimate; rolling-origin backtesting
  would be more robust.
- The LSTM is evaluated one-step-ahead rather than as a true multi-step
  two-year forecast.
- SARIMA residuals retain some autocorrelation (Ljung-Box significant); higher
  orders or explicit seasonal terms could be explored.
- Temperature is treated as observed (conditional forecast); an operational
  system would need a weather forecast instead.

---

## License

Released under the MIT License.

## Acknowledgements

Data from Open Power System Data and the Open-Meteo Archive API. Built with
statsmodels, scikit-learn and TensorFlow.
