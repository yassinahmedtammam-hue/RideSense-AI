import json
import pandas as pd
from config.settings import ASSETS
import streamlit as st
from components.ui import html, stats, panel, insight, go
from components.charts import chart, activity, bars, donut, BLUE, ORANGE, MINT
from config.settings import DATA, stamp, RF
from services.data_loader import dataset, result, DAYS
from views.geographic import draw, overview_points


def demo():
    state = st.session_state
    state.demo = True
    state.active = RF
    go(1)


@st.cache_data(show_spinner=False)
def summarize(signature):
    data = dataset()
    f = data.facts.iloc[data.clean]
    hourly = f.groupby(["hour","member"]).size().unstack(fill_value=0).rename(columns={1:"Member",0:"Casual"})
    daily = f.weekday.value_counts().sort_index().rename(index=dict(enumerate(d[:3] for d in DAYS)))
    bikes = f.electric.value_counts().sort_index().rename(index={0:"Classic",1:"Electric"})
    return (hourly[["Member","Casual"]], daily, bikes, f.minutes.mean(),
            f.groupby("weekend").member.mean(), f.groupby("member").minutes.median())


def snapshot():
    hourly = pd.read_csv(ASSETS/"hourly.csv",index_col=0)
    daily = pd.read_csv(ASSETS/"daily.csv",index_col=0).iloc[:,0]
    daily.index = [d[:3] for d in DAYS]
    bikes = pd.read_csv(ASSETS/"bikes.csv",index_col=0).iloc[:,0]
    bikes.index = ["Classic","Electric"]
    meta = json.loads((ASSETS/"summary.json").read_text())
    return hourly,daily,bikes,meta["avg"],dict(enumerate(meta["share"])),meta["median"]


def render():
    with st.container(key="hero"):
        html('<h1>RideSense <em class="accent">AI</em></h1><div class="hero-copy"><strong>Intelligent Mobility Analytics</strong>Explore Chicago’s bike-sharing patterns and predict rider type from a completed Divvy trip.</div>')
        with st.container(horizontal=True):
            st.button("Start Prediction",icon=":material/bolt:",type="primary",on_click=go,args=(1,))
            st.button("Explore Analytics",icon=":material/bar_chart:",on_click=go,args=(2,))
    if st.session_state.present:
        st.button("Explore Demo",on_click=demo,icon=":material/play_arrow:")
    if not DATA.exists():
        st.warning("Showing saved summer aggregates. Add Divvy_1500000.csv locally for trip filters, maps and individual records.")
        hourly,daily,bikes,avg,share,medians = snapshot()
        raw = result("cleaning").loc["Rows","raw"]
    else:
        raw = len(dataset().raw)
        sig = stamp(DATA)
        hourly, daily, bikes, avg, share, medians = summarize(sig)
    counts = hourly.sum()
    n = counts.sum()
    try:
        v = result("validation", False)
        models = v.model[v.model!="Neural"].nunique() + v.version[v.model=="Neural"].nunique()
        accuracy = f'{result("august_metrics").loc["Selected model","accuracy"]:.2%}'
    except FileNotFoundError:
        v, models, accuracy = None, "—", "—"
        st.warning("Validation or August results missing.")
    stats(("Total trips",f"{n:,}",f"Clean · {raw:,} raw",10),
          ("Member trips",f"{counts.Member:,}",f"{counts.Member/n:.1%} of clean trips",11),
          ("Casual trips",f"{counts.Casual:,}",f"{counts.Casual/n:.1%} of clean trips",12),
          ("Avg. duration",f"{avg:.1f} min","All clean trips",13),
          ("Architectures",models,"Compared in validation",5),
          ("Test accuracy",accuracy,"Forest · August",7))
    left,right = st.columns([1,1.8])
    with left:
        chart("mix","Rider split",donut(counts),height=255)
    with right:
        chart("hours","Hourly ride activity",activity(hourly),height=255)
    st.subheader("Key Insights")
    peak = hourly.sum(axis=1).idxmax()
    insight(f"<strong>{peak:02d}:00–{peak:02d}:59</strong> was the busiest hour with {hourly.loc[peak].sum():,} starts. "
            f"Members accounted for <strong>{share[False]:.1%}</strong> of weekday rides and <strong>{share[True]:.1%}</strong> on weekends. "
            f"Median duration was <strong>{medians[0]:.1f} minutes</strong> for casual trips and <strong>{medians[1]:.1f}</strong> for member trips.")
    a,b = st.columns(2)
    with a:
        chart("weekly","Weekly usage",bars(daily,"Day of week",color=MINT))
    with b:
        chart("bike","Bike type distribution",bars(bikes,"Bike type",color=[BLUE,ORANGE]))
    a,b = st.columns(2)
    with a, panel("city"):
        if DATA.exists():
            st.subheader("Trip starts in Chicago")
            points = overview_points(sig)
            draw(points,"Points",265)
            st.caption("Top 3,500 start cells by trips · 0.001° grid")
            st.button("Open map",on_click=go,args=(3,))
        else:
            st.subheader("Cleaning audit")
            st.dataframe(result("cleaning"))
    if v is not None:
        with b, panel("leader"):
            st.subheader("Model performance")
            st.caption("Mean macro F1 · three forward validation folds")
            for row in v.head(5).itertuples():
                st.progress(row.macro_f1,text=f"{row.model} · {row.version}     {row.macro_f1:.4f}")
            st.button("Compare models",on_click=go,args=(4,))
    st.caption("Descriptive summary of all cleaned trips. Equal monthly sampling limits comparisons of total demand.")
