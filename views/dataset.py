from io import BytesIO
import math
import numpy as np
import pandas as pd
import streamlit as st
from components.ui import title, stats
from components.inputs import filters
from services.data_loader import dataset, result
from services.preprocessing import make_features
from config.settings import DATA, stamp


def export(frame, idx, columns):
    output = BytesIO()
    for start in range(0,len(idx),25000):
        frame.loc[idx[start:start+25000],columns].to_csv(output,index=False,header=start==0)
    return output.getvalue()


@st.cache_data(show_spinner="Calculating column statistics…", max_entries=2)
def audit(signature,clean):
    data = dataset()
    frame = data.facts if clean else data.raw
    rows = []
    for col in frame:
        series = frame[col].iloc[data.clean] if clean else frame[col]
        rows.append([col,str(series.dtype),series.nunique(),series.isna().sum(),series.isna().mean()*100,
                     series.memory_usage(deep=True,index=False)/2**20])
    return pd.DataFrame(rows,columns=["Column","Type","Unique","Missing","Missing %","MiB"])


def browse(data, clean):
    prefix = "clean" if clean else "raw"
    frame = data.facts if clean else data.raw
    with st.expander("Filters"):
        idx = filters(data,"Clean" if clean else "Raw",prefix)
    columns = st.multiselect("Visible and exported columns",frame.columns,default=list(frame.columns),key=prefix+"cols")
    if not columns:
        st.info("Select a column to preview and export.")
        return
    a,b,c = st.columns([2,2,1])
    field = a.selectbox("Search column",list(frame.columns),key=prefix+"field")
    query = b.text_input("Contains",key=prefix+"query")
    size = c.selectbox("Rows per page",[25,50,100,250],key=prefix+"size")
    if query:
        mask = frame[field].iloc[idx].astype("string[pyarrow]").str.contains(query,case=False,regex=False,na=False)
        idx = idx[mask.to_numpy(dtype=bool)]
    if not len(idx):
        st.info("No matches. Check your search or filters.")
        return
    a,b,c = st.columns([2,1,1],vertical_alignment="center")
    order = a.selectbox("Sort all matches",["Original order",*columns],key=prefix+"order")
    reverse = b.toggle("Descending",key=prefix+"desc")
    if order!="Original order":
        idx = frame[order].iloc[idx].sort_values(ascending=not reverse,kind="stable").index.to_numpy()
    elif reverse:
        idx = idx[::-1]
    pages = math.ceil(len(idx)/size)
    page = c.number_input("Page",1,pages,key=prefix+"page"+str(pages))
    st.caption(f"{len(idx):,} matching rows · Page {page:,} of {pages:,}")
    st.dataframe(frame.loc[idx[(page-1)*size:page*size],columns],hide_index=True,width="stretch")
    st.caption("The export contains all matching rows in the selected order. Large exports can take a minute.")
    if st.button("Prepare filtered CSV",type="primary"):
        with st.spinner("Writing CSV in 25,000-row batches…"):
            st.download_button("Download filtered CSV",export(frame,idx,columns),prefix+".csv","text/csv",on_click="ignore")


def render():
    title("Dataset Explorer","Inspect local records, audit quality and export a filtered selection.")
    data = dataset()
    stats(("Raw rows",f"{len(data.raw):,}","Source CSV",8),("Cleaned",f"{len(data.clean):,}","Eligible durations",7),
          ("Development",f"{len(data.development):,}","Ended before August",5),("Holdout",f"{len(data.test):,}","Started in August",4))
    tabs = ["Raw Dataset","Cleaned Dataset","Feature Engineering","Data Quality","Statistical Summary"]
    view = st.segmented_control("Explore",tabs,default=tabs[0]) or tabs[0]
    if view in tabs[:2]:
        if view==tabs[1]:
            st.caption("Chronological records with derived fields. Optional station and coordinate fields remain in the raw table.")
        browse(data,view==tabs[1])
    elif view==tabs[2]:
        st.write("Monday is 0, Electric is 1 and weekends start at 5. Clock coordinates use a 24-hour circle. The duration transformation uses ln(1 + minutes).")
        st.dataframe(make_features(data.facts.iloc[data.development[:100]]),hide_index=True,width="stretch")
        st.caption("First 100 development trips · eight float32 inputs. Member is the target and never enters the feature matrix.")
    elif view==tabs[3]:
        st.subheader("Cleaning audit")
        st.dataframe(result("cleaning"),width="stretch")
        crosses = len(data.clean)-len(data.development)-len(data.test)
        st.write(f"Exact duplicate rows beyond first occurrence · {data.duplicates:,}. Trips crossing the cutoff · {crosses:,}. Crossings remain in the cleaned dataset and are excluded from both model splits.")
        clean = st.toggle("Inspect cleaned columns")
        table = audit(stamp(DATA),clean)
        st.caption(f"Column memory · {table.MiB.sum():.1f} MiB excluding index")
        st.dataframe(table.round(3),hide_index=True,width="stretch")
    else:
        st.subheader("Clean trip statistics")
        st.dataframe(data.facts[["minutes","hour","weekday","electric","member"]].iloc[data.clean].describe().T,width="stretch")
        st.subheader("Raw coordinates")
        st.dataframe(data.raw.select_dtypes("number").describe().T,width="stretch")
        with st.expander("Original notebook source audit"):
            st.dataframe(result("source_audit"),width="stretch")
