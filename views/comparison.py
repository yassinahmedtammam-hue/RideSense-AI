import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.charts import chart, heat, METRICS
from components.ui import title, insight, COLORS
from services.data_loader import result

NAME = {"Logistic":"Logistic Regression", "Tree":"Decision Tree", "Forest":"Random Forest"}


def candidates(file):
    frame = result(file,False)
    frame = frame[frame.version!="four_inputs"].copy()
    frame["Candidate"] = [NAME[m]+" · "+v if m in NAME else v.title()+" Neural Network"
                          for m,v in zip(frame.model,frame.version)]
    return frame


def render():
    title("Model Comparison","Forward validation on a fixed sample of 60,000 development trips · three chronological folds")
    all_rows = candidates("validation")
    best,second = all_rows.iloc[0],all_rows.iloc[1]
    insight(f"<strong>{best.Candidate}</strong> led on mean macro F1 at <strong>{best.macro_f1:.4f}</strong>, "
            f"{best.macro_f1-second.macro_f1:.4f} above {second.Candidate}. Macro F1 gives each rider class equal weight. "
            "The gap is small relative to fold variation.")
    st.caption("Only the selected forest received an August test evaluation. The export contains inference files for that forest and the deep network.")
    with st.expander("Models and metrics"):
        names = st.multiselect("Candidates",all_rows.Candidate,default=list(all_rows.Candidate))
        metrics = st.multiselect("Metrics",list(METRICS),default=list(METRICS),format_func=METRICS.get)
    if not names or not metrics:
        st.info("Choose at least one model and one metric.")
        return
    v = all_rows[all_rows.Candidate.isin(names)].set_index("Candidate")
    st.subheader("Validation leaderboard")
    st.dataframe(v[metrics+["fold_sd","seconds","size"]].rename(columns={**METRICS,"seconds":"Time (s)","size":"Mean size","fold_sd":"Macro F1 SD"}).round(5),width="stretch")
    st.caption("Time includes fitting and validation scoring per fold. Size counts tree nodes or learned parameters. Precision, recall and F1 use Member as positive.")
    tab = st.segmented_control("Compare",["Performance","Tuning","Cross-validation","Efficiency"],default="Performance")
    if tab=="Tuning":
        classical = v[v.model!="Neural"]
        if classical.empty:
            st.info("Select a classical model to compare default and tuned settings.")
            return
        for metric in metrics:
            fig = px.bar(classical,x=classical.model.map(NAME),y=metric,color="version",barmode="group",
                         labels={"x":"Model",metric:METRICS[metric],"version":"Settings"})
            chart("tune"+metric,"Default vs tuned · "+METRICS[metric],fig)
    elif tab=="Cross-validation":
        folds = candidates("fold_scores")
        folds = folds[folds.Candidate.isin(names)]
        metric = st.selectbox("Fold metric",metrics,format_func=METRICS.get)
        fig = px.line(folds,x="fold",y=metric,color="Candidate",markers=True,
                      labels={"fold":"Forward fold",metric:METRICS[metric]})
        fig.update_xaxes(dtick=1)
        chart("folds","Variation across future blocks",fig,"Each validation period follows its training dates.",440)
        st.dataframe(folds[["Candidate","fold",*metrics,"seconds","size"]],hide_index=True,width="stretch")
    elif tab=="Efficiency":
        metric = st.selectbox("Performance metric",metrics,format_func=METRICS.get)
        fig = px.scatter(v.reset_index(),x="seconds",y=metric,color="Candidate",hover_data=["size","fold_sd"],
                         labels={"seconds":"Fit and scoring time (s)",metric:METRICS[metric]})
        fig.update_traces(marker_size=14)
        chart("speed","Runtime vs performance",fig,"Times reflect the notebook’s training machine.",420)
    else:
        scores = v[metrics].rename(columns=METRICS)
        chart("leaderheat","Performance heatmap",heat(scores,fmt=".4f"),height=400)
        long = scores.reset_index().melt("Candidate",var_name="Metric",value_name="Score")
        chart("grouped","Scores by metric",px.bar(long,x="Metric",y="Score",color="Candidate",barmode="group"),height=430)
        if len(metrics)>=3:
            radar = go.Figure()
            for name,row in scores.iterrows():
                radar.add_scatterpolar(r=list(row)+[row.iloc[0]],theta=list(row.index)+[row.index[0]],name=name)
            radar.update_layout(polar=dict(radialaxis=dict(range=[0,1]),bgcolor="#101827"))
            chart("radar","Metric profiles",radar,"Use the legend to isolate a candidate.",520)
        else:
            st.caption("Select at least three metrics for the radar chart.")
