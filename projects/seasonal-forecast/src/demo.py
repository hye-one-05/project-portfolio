"""Compare two seasonal forecasters using expanding-window validation."""
import csv
from pathlib import Path
from statistics import NormalDist

import numpy as np
from statsforecast.models import AutoARIMA, AutoETS

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "quarters.csv"
SEASON, HORIZON = 4, 8


def fit_pair(values):
    return {
        "AutoARIMA": AutoARIMA(
            season_length=SEASON, ic="aicc", stepwise=False, approximation=False
        ).fit(np.log(values)),
        "AutoETS": AutoETS(season_length=SEASON, model="ZZZ").fit(values),
    }


def forecast(name, fitted):
    prediction = fitted.predict(h=HORIZON, level=[95])
    mean, low, high = (np.asarray(prediction[k]) for k in ("mean", "lo-95", "hi-95"))
    if name == "AutoARIMA":
        sigma = (high - low) / (2 * NormalDist().inv_cdf(0.975))
        mean = np.exp(mean + 0.5 * sigma**2)
    return mean


def compare(history, future):
    return {name: forecast(name, model) - future for name, model in fit_pair(history).items()}


def metrics(error):
    return float(np.sqrt(np.mean(error**2))), float(np.mean(np.abs(error)))


def main():
    with EXAMPLE.open(encoding="utf-8", newline="") as stream:
        values = np.array([float(row["synthetic_units"]) for row in csv.DictReader(stream)])
    if len(values) < 6 * SEASON + 2 * HORIZON or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Expected at least 40 ordered, finite, positive quarterly observations")
    train, test = values[:-HORIZON], values[-HORIZON:]
    errors = {"AutoARIMA": [], "AutoETS": []}
    for stop in (len(train) - 2 * HORIZON, len(train) - HORIZON):
        for name, error in compare(train[:stop], train[stop : stop + HORIZON]).items():
            errors[name].extend(error)
    holdout = compare(train, test)
    print("model      | CV RMSE | CV MAE | test RMSE | test MAE")
    for name, error in errors.items():
        cv_rmse, cv_mae = metrics(np.array(error))
        test_rmse, test_mae = metrics(holdout[name])
        print(f"{name:<10} | {cv_rmse:7.2f} | {cv_mae:6.2f} | {test_rmse:9.2f} | {test_mae:8.2f}")


if __name__ == "__main__":
    main()
