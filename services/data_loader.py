from dataclasses import dataclass
import numpy as np
import pandas as pd
import streamlit as st
from config.settings import DATA, ART, stamp

MONTHS = {6: "June", 7: "July", 8: "August"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
REQUIRED = ["ride_id", "rideable_type", "started_at", "ended_at", "member_casual"]
CUTOFF = pd.Timestamp("2024-08-01")


@st.cache_data(show_spinner=False)
def _result(name, indexed, signature):
    return pd.read_csv(ART / (name + ".csv"), index_col=0 if indexed else None)


def result(name, indexed=True):
    return _result(name, indexed, stamp(ART / (name + ".csv")))


@dataclass(frozen=True)
class Trips:
    raw: pd.DataFrame
    facts: pd.DataFrame
    clean: np.ndarray
    development: np.ndarray
    test: np.ndarray
    duplicates: int


def prepare(raw):
    # Preserve source values. All derived rows use the original RangeIndex.
    repeated = raw.ride_id.duplicated()
    duplicates = raw.duplicated() if repeated.any() else repeated
    if raw.loc[~duplicates, "ride_id"].dropna().duplicated().any():
        raise ValueError("Conflicting trip IDs. Check the source file.")
    start, end = [pd.to_datetime(raw[k], format="mixed", errors="coerce")
                  for k in ["started_at", "ended_at"]]
    bike, rider = [raw[k].str.strip().str.lower().astype("category")
                   for k in ["rideable_type", "member_casual"]]
    minutes = (end-start).dt.total_seconds() / 60
    mask = (~duplicates & raw.ride_id.notna() & bike.isin(["classic_bike", "electric_bike"])
            & rider.isin(["member", "casual"]) & minutes.between(0, 1440, inclusive="right"))
    clean = start[mask].sort_values().index.to_numpy()
    day = start.dt.dayofweek.fillna(-1).astype("int8")
    facts = pd.DataFrame(dict(minutes=minutes, hour=start.dt.hour.fillna(-1).astype("int8"),
                              weekday=day, weekend=day.ge(5), month=start.dt.month.fillna(-1).astype("int8"),
                              electric=bike.eq("electric_bike").astype("int8"),
                              member=rider.eq("member").astype("int8"),
                              started_at=start, ended_at=end, rideable_type=bike, member_casual=rider))
    return Trips(raw, facts, clean, clean[(end < CUTOFF).to_numpy()[clean]],
                 clean[(start >= CUTOFF).to_numpy()[clean]], int(duplicates.sum()))


@st.cache_resource(show_spinner="Reading and checking Divvy trips…", max_entries=1)
def _read(path, signature):
    dtype = {k: "category" for k in ("rideable_type", "member_casual", "start_station_name",
                                     "end_station_name")}
    dtype.update({k: "string[pyarrow]" for k in ("ride_id", "started_at", "ended_at",
                                                  "start_station_id", "end_station_id")})
    frame = pd.read_csv(path, dtype=dtype)
    for field in ["start_station_id", "end_station_id"]:
        if field in frame:
            frame[field] = frame[field].astype("category")
    if not set(REQUIRED).issubset(frame):
        raise ValueError("Required trip columns are missing.")
    return prepare(frame)


def dataset():
    signature = stamp(DATA)
    data = _read(DATA, signature)
    st.session_state["loaded_data"] = signature
    return data


def select(data, scope, month, day, bike, rider, duration, hours):
    idx = {"Raw": None, "Development": data.development, "Clean": data.clean}[scope]
    f = data.facts
    mask = np.ones(len(f), dtype=bool)
    for field, label, values in [("month", month, MONTHS), ("weekday", day, dict(enumerate(DAYS))),
                                ("rideable_type", bike, {"classic_bike":"Classic","electric_bike":"Electric"}),
                                ("member_casual", rider, {"member":"Member","casual":"Casual"})]:
        if label != "All":
            code = next(key for key, value in values.items() if value == label)
            mask &= f[field].eq(code).to_numpy()
    if duration is not None:
        mask &= f.minutes.between(*duration).to_numpy()
    if hours != (0, 23):
        mask &= f.hour.between(*hours).to_numpy()
    return np.flatnonzero(mask) if idx is None else idx[mask[idx]]
