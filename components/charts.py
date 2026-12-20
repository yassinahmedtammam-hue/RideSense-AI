import plotly.graph_objects as go
import streamlit as st
from components.ui import COLORS, panel

MINT, BLUE, VIOLET, ORANGE = COLORS[:4]
RIDER = {"Member": MINT, "Casual": VIOLET, "Classic": BLUE, "Electric": ORANGE}
METRICS = {"macro_f1": "Macro F1", "accuracy": "Accuracy", "precision": "Precision",
           "recall": "Recall", "f1": "F1", "auc": "ROC-AUC"}


def plot(fig, key, height=285):
    size = 16 if st.session_state.get("present") else 12
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", colorway=COLORS, margin=dict(l=8,r=10,t=12,b=6),
                      font=dict(family="Inter, Segoe UI, Arial", size=size, color="#b8c9e0"),
                      hoverlabel=dict(bgcolor="#182641", font_color="white"),
                      legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0),
                      modebar_remove=["lasso2d","select2d"])
    fig.update_xaxes(showgrid=False, automargin=True, zeroline=False)
    fig.update_yaxes(gridcolor="#233047", automargin=True, zeroline=False)
    st.plotly_chart(fig, key=key, theme=None, width="stretch", config={"displaylogo":False,"scrollZoom":False})


def chart(key, heading, fig, caption="", height=285):
    with panel(key):
        st.subheader(heading)
        plot(fig, key, height)
        if caption:
            st.caption(caption)


def bars(series, xlabel, ylabel="Trips", color=BLUE):
    fig = go.Figure(go.Bar(x=series.index, y=series.values, marker_color=color,
                          marker_cornerradius=6, hovertemplate="%{x} · %{y:,}<extra></extra>"))
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    return fig


def donut(counts):
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.74, sort=False,
                           marker_colors=[RIDER[x] for x in counts.index],
                           textinfo="none", direction="clockwise",
                           hovertemplate="%{label} · %{value:,} trips · %{percent}<extra></extra>"))
    fig.add_annotation(text=f"<b>{counts.iloc[0]/counts.sum():.1%}</b><br>{counts.index[0]}", showarrow=False,
                       font=dict(size=17,color="white"), x=.5, y=.5)
    return fig


def activity(table):
    fig = go.Figure()
    for name in table:
        color = RIDER[name]
        fig.add_scatter(x=table.index, y=table[name], name=name, line=dict(color=color,width=3,shape="spline",smoothing=.55),
                        fill="tozeroy", fillcolor="rgba(0,229,176,.07)" if name=="Member" else "rgba(148,134,255,.09)",
                        hovertemplate="%{y:,} trips")
    fig.update_layout(xaxis_title="Start hour · Chicago", yaxis_title="Trips", hovermode="x unified")
    fig.update_xaxes(dtick=3, range=[0,23])
    return fig


def heat(frame, xlabel="", ylabel="", fmt=".2f", corr=False):
    fig = go.Figure(go.Heatmap(z=frame.values,x=frame.columns,y=frame.index,showscale=False,
                  colorscale=["#8051ab","#1d2949",MINT] if corr else ["#17213c","#19708e","#00bd98"],
                  zmin=-1 if corr else None, zmax=1 if corr else None, xgap=3, ygap=3,
                  texttemplate="%{z:"+fmt+"}" if frame.shape[1] <= 10 else None,
                  hovertemplate="%{y} · %{x}<br>%{z:"+fmt+"}<extra></extra>"))
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    fig.update_yaxes(autorange="reversed")
    return fig
