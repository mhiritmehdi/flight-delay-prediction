# Flight Delay Prediction

This is a personal machine learning project I started during my first year at ENSAI. The goal is to predict whether a domestic flight in the United States will depart with a delay of at least 15 minutes.

Through this project, I wanted to work with a large real-world dataset, compare different machine learning models and understand which features could help predict flight delays.

## Dataset

The data comes from the US Bureau of Transportation Statistics (BTS) and covers domestic flights in 2024.

- Over 7.5 million flight records
- Cancelled flights and flights with missing delay information are excluded
- 700,000 flights used for training

I chose to split the data chronologically rather than randomly:

- January: initialization of historical statistics
- February to August: training
- September and October: validation
- November and December: testing

## Method

I used Python to process the data, create features and train three models.

The main features are:

- Scheduled departure time and day of the week
- Flight distance
- Number of scheduled departures at the same airport during the same hour
- Historical delay rates by airline, departure airport, arrival airport and route

To avoid data leakage, historical delay rates are calculated using only data from previous months.

I first trained a logistic regression model as a baseline, then compared it with two XGBoost models, with and without historical delay information.

## Results

| Model | Validation ROC-AUC | Validation AP |
|---|---:|---:|
| Logistic Regression | 0.6261 | 0.1959 |
| XGBoost (schedule features) | 0.6377 | 0.2089 |
| XGBoost (with historical features) | 0.6430 | 0.2197 |

The third model achieved the best results on the validation set.

Results on the test set:

- ROC-AUC: 0.6236
- Average Precision: 0.2478
- Precision: 24.7%
- Recall: 48.6%
- F1-score: 0.3278
- Accuracy: 64.3%

Adding historical delay information improved the validation results, although predicting flight delays remains difficult with the available features.

## Limitations and possible improvements

The model does not take into account weather conditions, real-time air traffic or unexpected events. Seasonal changes may also affect its performance.

Another limitation is that the availability of historical data and flight schedules at prediction time has not been verified.

Possible improvements include adding weather data, exploring new features and testing other machine learning models.

## Tools
- Python
- pandas and NumPy
- scikit-learn
- XGBoost
- Matplotlib
- Jupyter Notebook

## How to run the project
1. Install the dependencies:
   `pip install -r requirements.txt`
2. Download the 2024 monthly flight data from [BTS](https://www.transtats.bts.gov/) and place the files in `data/raw/`.
3. Run the pipeline:
   `python -m src.pipeline`
4. Run the notebooks in order to explore the results.

The raw datasets and trained model are not included in this repository because of their size.
