import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from components.ui import panel, title, insight, stats
from components.charts import chart, MINT, ORANGE
from components.inputs import trip_controls
from services.data_loader import result, DAYS
from services.prediction_service import scores, classify, sensitivity
from services.preprocessing import trip_input, make_features


def render():
    title("Explainable AI","Explore how the selected Random Forest uses trip information.")
    imp = result("importance").sort_values("mean",ascending=False)
    a,b = st.columns([1.35,1])
    with a:
        fig = go.Figure(go.Bar(x=imp["mean"],y=imp.index,orientation="h",marker_color=MINT,error_x=dict(array=imp["std"],color="#d5e6ff")))
        fig.update_layout(xaxis_title="Decrease in macro F1",yaxis_autorange="reversed")
        chart("importance","Global · grouped permutation importance",fig,"Four shuffles per input on 10,000 development trips. Error bars show one standard deviation.")
    with b, panel("ranking"):
        st.subheader("Reliance by input")
        st.dataframe(imp.round(5),width="stretch")
        st.write(f"Shuffling {imp.index[0]} and rebuilding dependent features produced the largest mean decline ({imp.iloc[0]['mean']:.4f}).")
    st.subheader("Local · what-if analysis")
    st.caption("Change one field. Every prediction rebuilds all eight features. Changes measure model sensitivity and cannot establish causality.")
    a,b = st.columns(2)
    with a, panel("original"):
        st.subheader("Original trip")
        trip = trip_controls("local",st.session_state.last[0] if "last" in st.session_state else None)
    with b, panel("whatif"):
        field = st.radio("Modify one input",["Duration","Hour","Weekday","Bike type"],horizontal=True)
        modified = list(trip)
        if field=="Duration":
            modified[0] = st.number_input("New minutes",0.,1440.,10.)
        elif field=="Hour":
            modified[1] = st.slider("New hour",0,23,8)
        elif field=="Weekday":
            modified[2] = st.selectbox("New day",DAYS)
        else:
            modified[3] = st.selectbox("New bike",["Classic","Electric"])
        if modified==list(trip):
            st.caption("Matching values yield the same score.")
        raw = pd.concat([trip_input(*trip),trip_input(*modified)],ignore_index=True)
        x,y = scores(raw)
        st.dataframe(make_features(raw).T.rename(columns={0:"Original",1:"Modified"}),width="stretch")
    stats(("Original",f"{x:.4f}",classify(x),10),("Modified",f"{y:.4f}",classify(y),1),
          ("Score change",f"{y-x:+.4f}","Member · uncalibrated",4))
    table = sensitivity(trip)
    fig = go.Figure(go.Bar(x=table.Change,y=table.Shift,marker_color=[MINT if v>=0 else ORANGE for v in table.Shift],
                           text=table.Shift.map("{:+.4f}".format),textposition="auto"))
    fig.update_layout(yaxis_title="Member score change")
    chart("sensitivity","Reference changes for the original trip",fig,"Each change starts from the original trip. The shifts do not add up to the prediction.")
