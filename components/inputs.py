import streamlit as st
from services.data_loader import DAYS, MONTHS, select
from services.prediction_service import PRESETS
from config.settings import schema

FIELDS = ["minutes", "hour", "day", "bike"]


def configure(prefix, trip):
    for field, value in zip(FIELDS, trip):
        st.session_state[prefix + field] = value


def trip_controls(prefix, default=None):
    state = st.session_state
    duration, start, weekday, kind = default or PRESETS["Weekend Leisure Ride"]
    config = schema()
    a,b = st.columns(2)
    bike = a.selectbox("Bike type", config["bikes"], index=config["bikes"].index(kind), key=prefix+"bike")
    minutes = b.number_input("Duration (min)", min_value=0., max_value=1440., value=float(duration), step=1., key=prefix+"minutes")
    day = st.selectbox("Day of week", config["weekdays"], index=config["weekdays"].index(weekday), key=prefix+"day")
    hour = st.slider("Starting hour", 0, 23, value=start, format="%02d:00", key=prefix+"hour")
    return minutes, hour, day, bike


def reset_filters(prefix):
    for key in list(st.session_state):
        if key.startswith(prefix + "_filter"):
            del st.session_state[key]


def filters(data, scope, prefix):
    k = prefix + "_filter"
    options = ["All"] + list(MONTHS.values())[:2 if scope=="Development" else 3]
    a,b,c,d = st.columns(4)
    month = a.selectbox("Month", options, key=k+"month"+scope)
    day = b.selectbox("Day of week", ["All"] + DAYS, key=k+"day")
    bike = c.selectbox("Bike type", ["All","Classic","Electric"], key=k+"bike")
    rider = d.selectbox("Rider category", ["All","Member","Casual"], key=k+"rider")
    a,b,c = st.columns([2,2,1], vertical_alignment="bottom")
    limit = max(1440, int(data.facts.minutes.max())+1) if scope=="Raw" else 1440
    duration = a.slider("Trip duration (min)", 0, limit, (0,limit), key=k+"time"+scope)
    hours = b.slider("Starting hour", 0, 23, (0,23), key=k+"hour")
    c.button("Reset Filters", key="reset"+prefix, on_click=reset_filters, args=(prefix,),width="stretch")
    idx = select(data, scope, month, day, bike, rider, None if duration==(0,limit) else duration, hours)
    if not len(idx):
        st.info("No trips match these filters. Expand the ranges or reset the filters.")
        st.stop()
    return idx
