import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk
import plotly.graph_objects as go
from components.ui import title, panel
from components.inputs import filters
from components.charts import plot
from services.data_loader import dataset


def locations(raw, idx, end="start", stations=False):
    keys = [end+"_lat",end+"_lng",end+"_station_name"]
    points = raw.loc[idx, keys].copy()
    points.columns = ["lat","lon","name"]
    points = points[points.lat.between(-90,90) & points.lon.between(-180,180)]
    if stations:
        return points.groupby("name", observed=True).agg(lat=("lat","median"),lon=("lon","median"),
                                                       trips=("lat","size")).reset_index()
    points = points[["lat","lon"]].round(3).groupby(["lat","lon"]).size().reset_index(name="trips")
    points["name"] = "Start" if end=="start" else "Destination"
    return points


def draw(points, mode, height=445):
    if points.empty:
        st.info("No valid coordinates for this selection.")
        return
    points = points.copy()
    points["radius"] = np.sqrt(points.trips)*3
    if mode == "Offline":
        fig = go.Figure(go.Scatter(x=points.lon,y=points.lat,mode="markers",text=points.name,
                          customdata=points.trips, marker=dict(size=points.radius.clip(3,22),color=points.trips,
                          colorscale="Teal",opacity=.6), hovertemplate="%{text} · %{customdata:,} trips<extra></extra>"))
        fig.update_layout(xaxis_title="Longitude", yaxis_title="Latitude")
        plot(fig,"offline"+str(height),height)
        return
    layer = pdk.Layer("HeatmapLayer",points,get_position=["lon","lat"],get_weight="trips",
                      radius_pixels=35, color_range=[[30,35,75],[82,70,210],[49,148,221],[0,229,176],[255,205,90]]) if mode=="Density" else pdk.Layer(
        "ScatterplotLayer",points,get_position=["lon","lat"],get_radius="radius",radius_min_pixels=3,
        radius_max_pixels=18,get_fill_color=[0,229,176,162],pickable=True,auto_highlight=True)
    deck = pdk.Deck(layers=[layer],map_provider="carto",map_style="dark",
                    initial_view_state=pdk.ViewState(latitude=41.89,longitude=-87.652,zoom=10.6),
                    tooltip={"text":"{name} · {trips} trips"} if mode!="Density" else False)
    st.pydeck_chart(deck, height=height, key="map"+str(height))


@st.cache_data(show_spinner=False)
def overview_points(signature):
    data = dataset()
    return locations(data.raw,data.clean).nlargest(3500,"trips")


def render():
    title("Geographic Intelligence","Explore starts and destinations across Chicago. Filters use the trip start time.")
    data = dataset()
    with st.expander("Geographic filters"):
        idx = filters(data,"Clean","geo")
    a,b = st.columns(2)
    end = a.radio("Location", ["Start","Destination"],horizontal=True)
    mode = b.radio("Layer", ["Stations","Density","Points","Offline"],horizontal=True)
    points = locations(data.raw,idx,"start" if end=="Start" else "end",mode=="Stations")
    with panel("map"):
        draw(points,mode)
        st.caption(f"{int(points.trips.sum()):,} of {len(idx):,} trips mapped. " +
                   ("Named stations use median coordinates." if mode=="Stations" else "Valid points grouped to 0.001° cells.") +
                   " Choose Offline for a coordinate plot if CARTO tiles or WebGL are unavailable.")
    for col, field, label in zip(st.columns(2),["start","end"],["Busiest starting stations","Most popular destinations"]):
        with col, panel(field):
            st.subheader(label)
            counts = data.raw[field+"_station_name"].iloc[idx].value_counts()
            st.dataframe(counts[counts>0].head(10).rename_axis("Station").rename("Trips"),width="stretch")
    st.caption("Rankings include all named stops, even when coordinates are missing. Unnamed stops are excluded.")
