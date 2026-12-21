import os
from time import perf_counter
import numpy as np
import pandas as pd
import streamlit as st
from config.settings import ART, RF, NN, schema, stamp
from services.preprocessing import make_features, trip_input

FILES = {RF: ["classical_pipeline.joblib"], NN: ["deep.keras", "neural_scaler.joblib"]}
PRESETS = {"Morning Commute": (12., 8, "Tuesday", "Classic"),
           "Weekend Leisure Ride": (35., 14, "Sunday", "Electric"),
           "Short City Ride": (5., 12, "Wednesday", "Classic"),
           "Evening Electric Ride": (22., 19, "Friday", "Electric")}


@st.cache_resource(show_spinner="Opening fitted model…", max_entries=2)
def _load(name, signature):
    # Keep dashboards available while the model runtime initializes.
    import joblib
    config = schema()
    if (config["winner"], config["variant"], config["target"]) != ("Forest", "tuned", {"member": 1, "casual": 0}):
        raise ValueError("Unexpected experiment schema. Restore the original export.")
    if name == RF:
        model = joblib.load(ART / FILES[RF][0])
        scaler = None
        if list(model.classes_) != [0, 1]:
            raise ValueError("Unexpected classifier labels.")
    else:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from tensorflow import keras
        scaler = joblib.load(ART / FILES[NN][1])
        model = keras.models.load_model(ART / FILES[NN][0], compile=False)
        if model.input_shape[-1] != 8 or model.output_shape[-1] != 1:
            raise ValueError("Unexpected network dimensions.")
    if list((model if scaler is None else scaler).feature_names_in_) != config["features"]:
        raise ValueError("Feature order differs from schema.json.")
    return model, scaler


def load(name):
    if name not in FILES:
        raise ValueError("Select a saved model.")
    signature = tuple(stamp(ART / f) for f in FILES[name] + ["schema.json"])
    result = _load(name, signature)
    st.session_state["loaded_" + name] = signature
    return result


def scores(raw, name=RF):
    model, scaler = load(name)
    x = make_features(raw)
    if name == RF:
        values = model.predict_proba(x)[:, 1]
    else:
        values = model(scaler.transform(x), training=False).numpy().ravel()
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid model output.")
    return values.astype(float)


def classify(score):
    return "Member" if score >= schema()["threshold"] else "Casual"


def predict(trip, name=RF):
    raw = trip_input(*trip)
    load(name)
    start = perf_counter()
    score = float(scores(raw, name)[0])
    elapsed = (perf_counter() - start) * 1000
    return dict(model=name, minutes=trip[0], hour=trip[1], day=trip[2], bike=trip[3],
                prediction=classify(score), member=score, casual=1-score,
                threshold=schema()["threshold"], inference_ms=round(elapsed, 2))


def sensitivity(trip, name=RF):
    raw = trip_input(*trip)
    cases = [raw]
    for field, replacement in zip(raw.columns, [10, 8, 0, 0]):
        cases.append(raw.assign(**{field: replacement}))
    values = scores(pd.concat(cases, ignore_index=True), name)
    return pd.DataFrame({"Change": ["Duration → 10 min", "Start → 08:00", "Day → Monday", "Bike → Classic"],
                         "Member score": values[1:], "Shift": values[1:] - values[0]})
