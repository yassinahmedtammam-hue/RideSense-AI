from html import escape
import pandas as pd
import streamlit as st
from components.inputs import configure, trip_controls
from components.ui import html, title, panel, insight
from services.preprocessing import trip_input, make_features
from services.prediction_service import PRESETS, predict, sensitivity
from config.settings import RF, NN


def reset():
    configure("pred", PRESETS["Weekend Leisure Ride"])
    st.session_state.pop("last",None)
    st.session_state["predictor"] = RF


def gauge(r):
    score = r["member"]
    threshold = r["threshold"]
    html(f"""<div style="text-align:center"><svg role="img" aria-label="Member score {score:.1%}" viewBox="0 0 300 165" style="width:100%;max-width:330px">
    <path d="M30 140A120 120 0 0 1 270 140" stroke="#263751" stroke-width="17" fill="none" stroke-linecap="round"/>
    <path d="M30 140A120 120 0 0 1 270 140" stroke="#00e5b0" stroke-width="17" fill="none" pathLength="100" stroke-linecap="round" stroke-dasharray="{100*score} 100"><animate attributeName="stroke-dasharray" from="0 100" to="{100*score} 100" dur=".55s"/></path>
    <path d="M150 4v32" transform="rotate({180*threshold-90} 150 140)" stroke="white" stroke-width="3"/>
    <text x="150" y="103" fill="#f8fafc" font-size="32" font-weight="700" text-anchor="middle">{r['prediction']}</text>
    <text x="150" y="131" fill="#91aac2" text-anchor="middle">{score:.2%} Member score</text></svg></div>""")


def results(bundle):
    trip, records = bundle
    r = records[0]
    gauge(r)
    st.markdown(f"**Member {r['member']:.2%}**　 ·　 **Casual {r['casual']:.2%}**")
    st.caption(f"{r['model']} · {r['inference_ms']:.2f} ms · {trip[0]:g} min · {trip[2]} {trip[1]:02d}:00 · {trip[3]}")
    direction = "reaches or exceeds" if r["prediction"]=="Member" else "falls below"
    st.write(f"The Member score {direction} the {r['threshold']:.2f} decision threshold. Both scores are uncalibrated.")
    if abs(r["member"]-r["threshold"]) < .05:
        st.warning("Close to the threshold. A small score change could reverse this label.")
    frame = pd.DataFrame(records)
    if len(records)==2:
        st.subheader("Models agree" if frame.prediction.nunique()==1 else "Models disagree")
        st.dataframe(frame[["model","prediction","member","casual","inference_ms"]],hide_index=True,width="stretch")
    table = sensitivity(trip,r["model"])
    strongest = table.loc[table.Shift.abs().idxmax()]
    explanation = f"Of four reference changes, {strongest.Change} shifts the Member score most ({strongest.Shift:+.4f})."
    st.write(explanation)
    with st.expander("One change at a time"):
        st.dataframe(table,hide_index=True)
        st.caption("These changes describe sensitivity. They cannot establish cause.")
    if st.button("Save Prediction to Session History",width="stretch"):
        st.session_state.history.extend(records)
        st.success("Saved to this session.")
    a,b = st.columns(2)
    a.download_button("Download CSV",frame.to_csv(index=False),"prediction.csv","text/csv",width="stretch")
    report = ('<!doctype html><meta charset="utf-8"><title>RideSense AI</title><style>body{font:16px Segoe UI,sans-serif;margin:5%;color:#162641}td,th{padding:9px;border:1px solid #abc}table{border-collapse:collapse}</style>'
              '<h1>RideSense AI · Completed trip</h1><p>Uncalibrated scores. Member is the positive class.</p>'
              +frame.T.to_html()+f'<p>{escape(explanation)}</p>'+table.to_html(index=False))
    b.download_button("Prediction report",report,"ridesense-report.html","text/html",width="stretch")


def render():
    state = st.session_state
    state.setdefault("history",[])
    demo = state.pop("demo",False)
    if demo:
        configure("pred",PRESETS["Weekend Leisure Ride"])
        state.predictor = RF
    elif "predminutes" not in state and "last" in state:
        configure("pred",state.last[0])
        state.predictor = state.last[1][0]["model"]
    title("AI Prediction","Estimate the recorded rider category for one completed Chicago trip.")
    a,b = st.columns(2)
    with a, panel("inputs"):
        st.subheader("Trip Configuration")
        name = st.selectbox("Prediction model",[RF,NN],format_func=lambda n:n+(" · Selected model" if n==RF else " · TensorFlow"), key="predictor")
        state.active = name
        st.caption("Example trips")
        columns = st.columns(2)
        for i,(label,values) in enumerate(PRESETS.items()):
            columns[i%2].button(label,on_click=configure,args=("pred",values),width="stretch")
        trip = trip_controls("pred")
        valid = trip[0] > 0
        if valid:
            with st.expander("Eight model features"):
                st.dataframe(make_features(trip_input(*trip)).T.rename(columns={0:"Value"}))
        else:
            st.warning("Duration must be greater than zero.")
        run = st.button("Predict Rider Type",type="primary",width="stretch",disabled=not valid)
        compare = st.button("Compare Both Models",width="stretch",disabled=not valid)
        st.button("Reset Inputs",on_click=reset,width="stretch")
    with b, panel("output"):
        st.subheader("Prediction Results")
        if valid and (run or compare or demo):
            with st.spinner("Scoring the completed trip…"):
                models = [name] + ([NN if name==RF else RF] if compare else [])
                state.last = (trip,[predict(trip,m) for m in models])
        if "last" in state:
            if state.last[0]!=trip or state.last[1][0]["model"]!=name:
                st.warning("These are the previous results. Predict again to apply your changes.")
            results(state.last)
        else:
            insight("Select <strong>Predict Rider Type</strong> to score this trip, or compare both fitted models to see whether they agree.")
            if valid:
                st.subheader("Trip preview")
                st.markdown(f"**{trip[3]} bike** · {trip[0]:g} minutes · {trip[2]} at {trip[1]:02d}:00")
                preview = make_features(trip_input(*trip)).iloc[0]
                st.caption("The four inputs also generate these values before scoring.")
                st.dataframe(preview.iloc[4:].rename("Engineered value").to_frame(),width="stretch")
            st.caption("Inference runs on the app server. The threshold applies to uncalibrated Member scores.")
            if st.button("Explore Demo",width="stretch"):
                state.demo = True
                st.rerun()
    st.subheader("Session history")
    if state.history:
        history = pd.DataFrame(state.history)
        st.dataframe(history,hide_index=True,width="stretch")
        st.download_button("Export history",history.to_csv(index=False),"history.csv","text/csv")
        st.button("Clear Prediction History",on_click=state.history.clear)
    else:
        st.caption("Saved predictions will appear here for this session.")
