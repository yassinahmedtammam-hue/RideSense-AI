import numpy as np
import pandas as pd
from config.settings import schema


def trip_input(minutes, hour, day, bike):
    config = schema()
    days, bikes = config["weekdays"], config["bikes"]
    if day not in days or bike not in bikes:
        raise ValueError("Choose a weekday and a Classic or Electric bike.")
    row = pd.DataFrame([[minutes, hour, days.index(day), bikes.index(bike)]],
                       columns=config["raw_inputs"])
    make_features(row)
    return row


def make_features(raw):
    """Match the exported predict.py formulas and cast only after engineering."""
    config = schema()
    x = raw[config["raw_inputs"]].astype(float).copy()
    valid = (x.minutes.between(0, 1440, inclusive="right") &
             x.hour.isin(range(24)) & x.weekday.isin(range(7)) & x.electric.isin([0, 1]))
    if not valid.all():
        raise ValueError("Use a positive duration up to 1,440 minutes, hour 0–23, day 0–6 and bike 0 or 1.")
    x["weekend"] = x.weekday.ge(5).astype(float)
    angle = 2 * np.pi * x.hour / 24
    x["sin_hour"] = np.sin(angle)
    x["cos_hour"] = np.cos(angle)
    x["log_minutes"] = np.log1p(x.minutes)
    return x[config["features"]].astype("float32")
