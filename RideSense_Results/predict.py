from pathlib import Path
import json, joblib
import numpy as np
import pandas as pd
from tensorflow import keras
ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / 'schema.json').read_text(encoding='utf-8'))
BASE, FEATURES = config['raw_inputs'], config['features']
DAYS, BIKES = config['weekdays'], config['bikes']
winner, variant = config['winner'], config['variant']
THRESHOLD = config['threshold']
if winner == 'Neural':
    final_scaler = joblib.load(ROOT / 'neural_scaler.joblib')
    selected = keras.models.load_model(ROOT / (variant + '.keras'), compile=False)
else:
    selected = joblib.load(ROOT / 'classical_pipeline.joblib')

def make_features(raw):
    x = raw[BASE].astype(float).copy()
    valid = (x.minutes.between(0, 1440, inclusive='right') &
             x.hour.isin(range(24)) & x.weekday.isin(range(7)) & x.electric.isin([0,1]))
    if not valid.all():
        raise ValueError('Check duration (0 to 1440, excluding 0), hour, weekday and bike code.')
    x['weekend'] = x.weekday.ge(5).astype(float)
    angle = 2 * np.pi * x.hour / 24
    x['sin_hour'] = np.sin(angle)
    x['cos_hour'] = np.cos(angle)
    x['log_minutes'] = np.log1p(x.minutes)
    return x[FEATURES].astype('float32')


def trip_input(minutes, hour, day, bike):
    if day not in DAYS or bike not in BIKES:
        raise ValueError('Use a full weekday name and Classic or Electric.')
    row = pd.DataFrame([[minutes, hour, DAYS.index(day), BIKES.index(bike)]], columns=BASE)
    make_features(row)  # Reuse the same validation rules.
    return row


def neural_scores(model, scaled):
    return np.concatenate([model(scaled[i:i+8192], training=False).numpy().ravel()
                           for i in range(0, len(scaled), 8192)])


def predict_scores(raw):
    features = make_features(raw)
    if winner == 'Neural':
        return neural_scores(selected, final_scaler.transform(features))
    return selected.predict_proba(features)[:, 1]


def explain_trip(row):
    original = float(predict_scores(row)[0])
    label = 'Member' if original >= THRESHOLD else 'Casual'
    print(f'Prediction = {label} | Member score = {original:.4f}')
    if abs(original - THRESHOLD) < 0.05:
        print('This example is close to the decision threshold.')
    alternatives = []
    for field, replacement in zip(BASE, [10, 8, 0, 0]):
        alternate = row.copy()
        alternate[field] = replacement
        score = float(predict_scores(alternate)[0])
        alternatives.append([field, row[field].iloc[0], replacement, score, score-original])
    return pd.DataFrame(alternatives, columns=['input','original','replacement','new_score','change'])


if __name__ == '__main__':
    print(explain_trip(trip_input(35, 14, 'Sunday', 'Electric')))
