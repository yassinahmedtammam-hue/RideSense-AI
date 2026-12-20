from importlib import import_module
import logging
import streamlit as st
from config.settings import ASSETS, ART, DATA, VERSION, RF, NN, stamp
from components.ui import styles, html, go, uri
from services.prediction_service import FILES

PAGES = ["Overview","AI Prediction","Data Analytics","Geographic Intelligence","Model Comparison",
         "Deep Learning","Explainable AI","Model Evaluation","Dataset Explorer","About Project"]
MODULES = ["overview","prediction","analytics","geographic","comparison","deep_learning",
           "explainability","evaluation","dataset","about"]
GUIDE = [0,2,4,5,1,6,7]
state = st.session_state
st.set_page_config(page_title="RideSense AI · Intelligent Mobility", page_icon=str(ASSETS/"logo.svg"),
                   layout="wide", initial_sidebar_state="auto")
styles()
state.setdefault("page", 0)
state.setdefault("active", RF)


def start_guide():
    go(0)


def status(name):
    try:
        signature = stamp(DATA) if name=="data" else tuple(stamp(ART/f) for f in FILES[name]+["schema.json"])
    except OSError:
        return "Missing"
    return '<span style="color:#00e5b0">Loaded</span>' if state.get("loaded_"+name)==signature else "On disk"


with st.sidebar:
    logo = uri((ASSETS/"logo.svg").read_bytes())
    html(f'<div class="brand"><img src="{logo}" alt=""><div><b>RideSense <span>AI</span></b><small>Intelligent Mobility Platform</small></div></div>')
    st.toggle("Presentation Mode", key="present", on_change=start_guide)
    html('<div class="kicker">GUIDED DEMO</div>' if state.present else '<div class="kicker">WORKSPACE</div>')
    for i in GUIDE if state.present else range(10):
        st.button(PAGES[i], key=f"nav{i}", width="stretch", type="primary" if i==state.page else "secondary",
                  on_click=go, args=(i,))
    footer = st.empty()

i = state.page
if state.present:
    pos = GUIDE.index(i)
    left,center,right = st.columns([1,3,1],vertical_alignment="center")
    left.button("Previous", disabled=pos==0, on_click=go,args=(GUIDE[pos-1],),width="stretch")
    center.progress((pos+1)/len(GUIDE),text=f"{pos+1} of {len(GUIDE)}   ·   {PAGES[i]}")
    right.button("Next" if pos<6 else "Restart",on_click=go,args=(GUIDE[(pos+1)%7],),width="stretch")
else:
    html(f'<div class="cap"><div class="kicker">RIDESENSE &nbsp; / &nbsp; {PAGES[i].upper()}</div><div class="place">Chicago, IL &nbsp; · &nbsp; Jun – Aug 2024</div></div>')

try:
    if i in (2,3,8) and not DATA.exists():
        st.title(PAGES[i])
        st.info("Saved summaries only. Place Divvy_1500000.csv beside app.py and refresh to enable individual records, geographic layers and filters.")
        if i == 8:
            from services.data_loader import result
            st.dataframe(result("cleaning"))
            st.dataframe(result("source_audit"))
        elif i == 2:
            for figure in ["class_counts","duration","timing","correlation"]:
                st.image(str(ART/(figure+".png")),caption="Development trips · June and July 2024")
        else:
            st.write("The original geographic coordinates are excluded from this repository. Explore the saved summer totals on Overview.")
            st.button("View overview",on_click=go,args=(0,))
    else:
        import_module("views."+MODULES[i]).render()
except FileNotFoundError as exc:
    st.warning(f"Missing local file — {exc.filename or exc}. Restore the original file and reload this view.")
except Exception as exc:
    logging.exception("Unable to display %s", PAGES[i])
    st.error(f"Unable to finish this view. {exc}")
    st.caption("Check the local export and installed versions. Other pages remain available.")
finally:
    footer.markdown(f'<div class="status"><div class="kicker">LOCAL RESOURCES</div><div>Random Forest <b>{status(RF)}</b></div><div>Deep network <b>{status(NN)}</b></div><div>Trip dataset <b>{status("data")}</b></div><div>Selected <b>{state.active}</b></div><div>RideSense AI <b>v{VERSION}</b></div></div>', unsafe_allow_html=True)
