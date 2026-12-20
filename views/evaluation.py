import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import title, stats, insight, panel
from components.charts import heat, chart, bars, METRICS, MINT
from services.data_loader import result
from config.settings import ART


def render():
    metrics = result("august_metrics")
    m = metrics.loc["Selected model"]
    delta = m-metrics.loc["Always Member"]
    cm = result("confusion_matrix")
    tn,fp,fn,tp = cm.values.flatten()
    title("Model Evaluation",f"Tuned Random Forest · {cm.values.sum():,} August holdout trips · Member is positive")
    stats(*[(label, f"{m[k]:.2%}" if k=="accuracy" else f"{m[k]:.4f}", "August test",7) for k,label in METRICS.items()])
    insight(f"Against always predicting Member, accuracy rose <strong>{delta.accuracy*100:.2f} percentage points</strong> "
            f"and macro F1 rose <strong>{delta.macro_f1:.4f}</strong>. "
            f"The forest identified {tp/(tp+fn):.1%} of members but only {tn/(tn+fp):.1%} of casual trips.")
    st.dataframe(metrics.rename(columns=METRICS).round(5),width="stretch")
    a,b = st.columns(2)
    with a:
        chart("cm","Confusion matrix",heat(cm,"Predicted","Recorded",",d"))
    with b, panel("report"):
        st.subheader("Classification report")
        report = pd.DataFrame(index=cm.index)
        report["Precision"] = cm.values.diagonal()/cm.sum(axis=0)
        report["Recall"] = cm.values.diagonal()/cm.sum(axis=1)
        report["F1"] = 2*report.Precision*report.Recall/(report.Precision+report.Recall)
        report["Support"] = cm.sum(axis=1)
        st.dataframe(report.round(4),width="stretch")
        cases = {"True positive":(tp,"Member","Member"),"True negative":(tn,"Casual","Casual"),
                 "False positive":(fp,"Casual","Member"),"False negative":(fn,"Member","Casual")}
        case = st.selectbox("Inspect a decision",list(cases))
        n,actual,predicted = cases[case]
        st.write(f"{n:,} {actual} trips were classified as {predicted}.")
    st.subheader("Error analysis")
    errors = result("segment_errors",False)
    errors["Bike"] = errors.rideable_type.str.split("_").str[0].str.title()
    errors["Period"] = errors.weekend.map({True:"Weekend",False:"Weekday"})
    fig = px.bar(errors,x="Bike",y="error_rate",color="Period",barmode="group",hover_data=["trips"],
                 labels={"error_rate":"Error rate"})
    fig.update_yaxes(tickformat=".0%")
    worst = errors.loc[errors.error_rate.idxmax()]
    chart("segments","Mistakes by bike and day group",fig,f"Highest error rate · {worst.Bike} / {worst.Period} ({worst.error_rate:.1%} of {worst.trips:,} trips).")
    rel = result("reliability")
    fig = go.Figure(go.Scatter(x=rel.mean_score,y=rel.observed_share,mode="lines+markers",name="August",customdata=rel.trips,
                            hovertemplate="Mean %{x:.3f} · Observed %{y:.3f} · %{customdata:,} rides<extra></extra>"))
    fig.add_scatter(x=[0,1],y=[0,1],name="Perfect agreement",line_dash="dash")
    fig.update_layout(xaxis_title="Mean Member score",yaxis_title="Observed Member share")
    a,b = st.columns(2)
    with a:
        chart("reliability","Reliability diagram",fig,"Distance from the diagonal shows disagreement in each bin. Scores remain uncalibrated.")
    with b:
        chart("dist","Score distribution",bars(rel.trips,"Member score bin",color=MINT),"Small bins give less precise estimates of observed membership.")
    if (ART/"test_performance.png").exists():
        st.image(str(ART/"test_performance.png"),caption="Original August ROC curve and confusion matrix · frozen model",width="stretch")
    else:
        st.info("Restore test_performance.png to view the original ROC curve.")
    st.subheader("Conclusion")
    st.write("The model can help analysts explore historical trips with missing labels and compare patterns across groups. The high number of missed casual rides can distort estimates of group sizes. Verify estimates against labeled samples before planning services. A score cannot verify a subscription.")
