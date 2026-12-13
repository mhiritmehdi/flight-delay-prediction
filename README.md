# Flight Delay Prediction

A retrospective machine learning study of US domestic departure delays using 2024 BTS Marketing Carrier On-Time Performance data. A delay is at least 15 minutes; cancelled flights and missing outcomes are excluded.

## Data and method

7,546,968 flight records were processed, of which 7,444,060 were eligible. January initializes historical statistics. February–August supplies a reproducible random sample of 100,000 eligible flights per month (700,000 total). September–October is validation (1,267,948); November–December is held-out testing (1,239,158).

Features include cyclic departure time and weekday, distance, scheduled departures in the same airport/hour, and cumulative prior-month delay rates by carrier, origin, destination and route. Rates use a 20-flight prior with mean 0.2. Monthly updates are retrospective and assume prior-month outcomes are available; actual BTS publication latency and schedule availability two hours before departure are not verified. No weather data is used. No same-month outcomes enter the features. The test period is not used for fitting or threshold selection.

## Results

| Model | Validation ROC-AUC | Validation AP |
|---|---:|---:|
| Logistic regression | 0.6261 | 0.1959 |
| XGBoost schedule | 0.6377 | 0.2089 |
| XGBoost enriched | 0.6430 | 0.2197 |

The enriched model was selected by validation average precision. The decision threshold (0.2380) maximizes validation F1. Test ROC-AUC: 0.6236; AP: 0.2478 (prevalence baseline 0.1791); precision: 0.2472; recall: 0.4860; F1: 0.3278. Accuracy: 0.6430. The model is not suitable for operational deployment. The gain from enriched features is established on validation, not by comparing against a different test period. Seasonal distribution shift and limited predictors remain important limitations.

## Reproduce

Use Python 3.11 or 3.12. Install `pip install -r requirements.txt`. Download the twelve monthly 2024 archives from [BTS](https://www.transtats.bts.gov/) (Marketing Carrier On-Time Performance, beginning January 2018), and place them in `data/raw/`. The loader accepts ZIP archives or extracted official CSVs. Run `python -m src.pipeline` from the repository root. On macOS, XGBoost may require `brew install libomp`.

The four notebooks are executed reports of the pipeline outputs; run them in order after training to regenerate the tables and charts. The committed JSON and CSV contain actual experimental results. Raw data and model binaries are excluded from Git. The model artifact generated locally includes history through December for hypothetical later flights, not for reproducing historical test predictions.
