import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import title, stats
from components.inputs import filters
from components.charts import chart, activity, donut, bars, heat, RIDER, BLUE, ORANGE, MINT, VIOLET
from services.data_loader import dataset, DAYS, MONTHS
from services.preprocessing import make_features


def render():
    title("Data Analytics","Explore timing, rider mix and trip duration. Start times use Chicago local time.")
    data = dataset()
    scope = st.radio("Data scope", ["Development","Full summer · descriptive only"], horizontal=True)
    dev = scope=="Development"
    st.caption("Only trips completed before August 1 are included." if dev else "All cleaned rides, including August holdout and cutoff crossings. Keep this view separate from model selection.")
    with st.expander("Filter trips",expanded=True):
        idx = filters(data,"Development" if dev else "Clean","eda")
    cols = ["minutes","hour","weekday","weekend","electric","member","month","started_at"]
    f = data.facts.loc[:,cols].iloc[idx]
    n = len(f)
    stats(("Filtered trips",f"{n:,}","Clean records",10),("Member share",f"{f.member.mean():.1%}","Recorded labels",11),
          ("Median duration",f"{f.minutes.median():.2f} min","50th percentile",13),
          ("Peak hour",f"{f.hour.mode()[0]:02d}:00","Most starts",2))
    view = st.segmented_control("Analysis",["Rider mix","Duration","Activity","Relationships"],default="Rider mix",selection_mode="single") or "Rider mix"
    left,right = st.columns(2)
    labels = {1:"Member",0:"Casual"}
    days = dict(enumerate(d[:3] for d in DAYS))
    if view=="Rider mix":
        riders = f.member.value_counts().rename(index=labels)
        bikes = f.electric.value_counts().rename(index={1:"Electric",0:"Classic"})
        with left:
            chart("rider","Rider type distribution",donut(riders),f"{riders.index[0]} represents {riders.iloc[0]/n:.1%} of selected rides.")
        with right:
            chart("types","Bike type distribution",bars(bikes,"Bike type",color=[RIDER[k] for k in bikes.index]),
                  f"{bikes.index[0]} accounts for {bikes.iloc[0]:,} trips.")
        weekend = f.groupby("weekend").member.mean().rename(index={False:"Weekday",True:"Weekend"})
        months = f.month.value_counts().sort_index().rename(index=MONTHS)
        with left:
            chart("week","Weekday vs weekend",bars(100*weekend,"Day group","Members (%)",MINT),
                  "Member share · " + " / ".join(f"{k} {v:.1%}" for k,v in weekend.items()))
        with right:
            chart("monthly","Monthly trip trends",bars(months,"Start month"),
                  "Each month began with 500,000 sampled trips. Counts reflect filtering and cleaning.")
    elif view=="Duration":
        cap = st.toggle("Zoom histogram to the first hour",value=True)
        durations = f.minutes[f.minutes<=60] if cap else f.minutes
        counts,edges = np.histogram(durations,bins=60, range=(0,60) if cap else None)
        hist = bars(pd.Series(counts,index=edges[:-1]),"Duration bin start (min)",color=MINT)
        if not len(durations):
            st.info("No selected trips fall within the first hour. Turn off histogram zoom for the full range.")
        with left:
            chart("hist","Trip duration histogram",hist,f"{len(durations)/n:.1%} of filtered rides fall in the displayed range.")
        sample = f.sample(min(n,6000),random_state=42)
        with right:
            fig = px.box(sample,x=sample.member.map(labels),y="minutes",points=False,
                         labels={"x":"Rider type","minutes":"Duration (min)"})
            chart("box","Trip duration boxplot",fig,f"Boxes show the middle half of durations. Fixed sample of {len(sample):,} trips. Outliers hidden.")
        means = f.groupby("member").minutes.mean().rename(index=labels)
        chart("means","Trip duration by rider type",bars(means,"Rider type","Mean minutes",[RIDER[k] for k in means.index]),
              "All filtered durations contribute to the mean, including rides above the histogram range.")
    elif view=="Activity":
        hourly = f.groupby(["hour","member"]).size().unstack(fill_value=0).rename(columns=labels)
        daily = f.weekday.value_counts().sort_index().rename(index=days)
        with left:
            chart("hourly","Hourly activity",activity(hourly),f"Starts peak at {hourly.sum(axis=1).idxmax():02d}:00.")
        with right:
            chart("daily","Daily activity",bars(daily,"Day of week",color=VIOLET),f"{daily.idxmax()} has {daily.max():,} starts across the selected period.")
        pivot = f.groupby(["weekday","hour"]).size().unstack(fill_value=0).rename(index=days)
        chart("grid","Hourly activity heatmap",heat(pivot,"Starting hour","Day",",d"),
              f"The busiest day and hour combination has {pivot.values.max():,} trips.")
    else:
        sample = f.sample(min(n,3500),random_state=42)
        fig = px.scatter(sample,x=sample.hour+sample.started_at.dt.minute/60,y="minutes",log_y=True,
                         color=sample.member.map(labels),color_discrete_map=RIDER,opacity=.45,
                         labels={"x":"Starting hour","minutes":"Duration (min, log scale)","color":"Rider"})
        chart("scatter","Start hour vs duration",fig,f"Fixed sample of {len(sample):,} trips. A log axis keeps both brief and long rides visible.",360)
        matrix = make_features(f).assign(member=f.member).corr()
        chart("corr","Feature correlations",heat(matrix, corr=True),
              "Pearson correlation measures linear association. Constant inputs have blank cells. Member is the target.",520)
