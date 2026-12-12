# Forecasting Texas Grid Demand to Prevent Blackouts

**Day-ahead hourly electricity load forecasting for the ERCOT grid with LSTM and GRU neural networks**

A weather-informed LSTM forecasts tomorrow's hourly Texas electricity demand with **3.15% average error (about 1.8 GW per hour)**, beating every classical baseline tested, including on a record 91.1 GW peak the model never saw in training.

> Graduate team project · ADTA 5560, University of North Texas · Fall 2026
> **Team Networkers:** Melissa Agbaje (team lead), Thanh Ngan Le, Bissy Olajide, Cody Newell, Shelley Brawner

---

## Why this matters

Electricity can't be stored cheaply at scale, so grid operators commit power plants a day ahead based on forecast demand. Forecast too low and the grid runs short; forecast too high and costly generation sits idle. Texas raises the stakes: the ERCOT grid serves about 27 million customers with very limited ability to import power, Winter Storm Uri (February 2021) left more than 4.5 million people without power, and demand keeps setting records.

## The task

Each day at 8:00 a.m., forecast total ERCOT load for each of the next 24 hours (9:00 a.m. through 8:00 a.m. the next day), the decision point for day-ahead generation scheduling.

## Data

| Source | What | Coverage |
| --- | --- | --- |
| [ERCOT Hourly Load Data Archive](https://www.ercot.com/gridinfo/load/load_hist) | Total and weather-zone load (MW) | Jan 2004 – Sep 2026 |
| [NOAA Local Climatological Data v2](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data) | Temperature, dew point, humidity, wind, precipitation at 8 airport stations, one per ERCOT weather zone | Same period |

The final dataset holds **199,416 consecutive hours with no missing values**. Preparation included mapping zone names that changed across years, resolving daylight-saving duplicates and gaps, converting NOAA readings to ERCOT's clock, removing flagged readings, and filling short weather gaps by interpolation.

## Approach

**Split by time, no shuffling:** train 2004–2023 · validate 2024 · test Jan 2025 – Sep 2026 (637 forecast days, 15,288 hourly forecasts per model).

**Baselines:** seasonal naive (same hour last week), naive (same hour yesterday), and a rolling SARIMA(2,0,1)(1,1,1)₂₄ selected by AIC and re-estimated monthly.

**Neural networks:** LSTM and GRU with two inputs: the past *L* hours of load, weather and calendar features (one 64-unit recurrent layer), plus the known calendar and weather for the 24 target hours. A dense layer forecasts all 24 hours at once.

**Level normalization:** load grew about 70% from 2004 to 2025, and the test period exceeds anything in training. Each sample is scaled by its own trailing one-week average, so the network learns the *shape* of the day while the recent level carries the growth. An earlier version without this drifted 9 GW low by 2026.

**Experiments:** LSTM vs. GRU · 24, 168 and 336-hour lookback windows · with and without weather · a separate Winter Storm Uri stress test (trained on 2004–2019, tested Jan–Mar 2021, outage hours scored separately).

**Statistics:** ADF and KPSS stationarity tests, Chow and CUSUM structural-break tests, and Diebold-Mariano tests with Newey-West standard errors to check that accuracy differences are real.

## Results

| Model (test period) | MAPE | MAE | RMSE |
| --- | --- | --- | --- |
| **LSTM, 24 h lookback, with weather** | **3.15%** | **1,760 MW** | **2,237 MW** |
| GRU, 24 h lookback, with weather | 3.29% | 1,864 MW | 2,341 MW |
| LSTM, no weather | 3.95% | 2,219 MW | 3,050 MW |
| SARIMA(2,0,1)(1,1,1)₂₄ | 4.08% | 2,295 MW | 3,245 MW |
| Naive (same hour yesterday) | 4.35% | 2,460 MW | 3,489 MW |
| Seasonal naive (same hour last week) | 8.11% | 4,552 MW | 6,377 MW |

## Key findings

- **Beats classical models:** 23% lower error than SARIMA and 28% lower than the naive forecast, significant on Diebold-Mariano tests (p < 0.001), and each network trained in under 5 minutes on a T4 GPU.
- **Weather matters most in the cold:** weather inputs cut error by about 20% overall, 29% in winter, and **44% in the coldest 5% of hours**.
- **Winter Storm Uri:** outside the outage hours, the weather-informed LSTM's error was **6.46% vs. 11.55% for SARIMA**. During rolling outages, the model forecast the demand freezing weather would create, not the outage-reduced load, so the gap roughly measures unserved demand.
- **Shorter lookback wins:** a 24-hour window beat one- and two-week windows for both cell types.
- **Simple models still have a place:** SARIMA was best for the first three hours ahead, and yesterday's load was best in the highest-demand summer hours.

## Limitations

Observed weather stood in for weather forecasts, so weather-model accuracy is a best case. Results come from one training run per configuration (GPU reruns vary by about 0.1 point of MAPE), each zone uses one airport station, and the models give point forecasts only.

## Repository contents

Suggested layout (adjust to match your files):

```
├── notebooks/        # data preparation, modeling, evaluation
├── figures/          # charts used in the report
├── report/           # final report (PDF)
└── README.md
```

## Tools

Python · TensorFlow / Keras · statsmodels · pandas · NumPy · Matplotlib · Google Colab (NVIDIA T4 GPU)
