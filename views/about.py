import json
import streamlit as st
from components.ui import title, panel, insight
from config.settings import ROOT, schema

STAGES = {
    "Data Collection":"The source sample contains 500,000 Divvy trips per month from June through August 2024. Sampling used seed 42 without replacement.",
    "Data Understanding":"Each row describes one completed trip. A ride ID identifies a trip. The data cannot link repeat customers.",
    "Data Cleaning":"Remove exact copies and check conflicting IDs. Keep valid categories and durations above zero through 24 hours. Station fields are optional.",
    "Exploratory Data Analysis":"Compare timing and duration only on trips ending before August. Equal monthly sampling changes the weight of each month.",
    "Feature Engineering":"Add weekend, two circular clock coordinates and log-transformed duration to the four inputs. Omit IDs, geography and target from the feature matrix.",
    "Preprocessing":"Fit StandardScaler on training rows within each fold. The forest pipeline includes scaling. The neural network uses a separate fitted scaler.",
    "Model Training":"Compare logistic regression, a decision tree, a random forest and two dense networks. The deep network uses 64, 32 and 16 ReLU units plus a sigmoid output.",
    "Cross Validation":"Three forward folds use 60,000 development rides. Each training block excludes unfinished trips at the validation boundary.",
    "Hyperparameter Tuning":"Compare default settings with stronger logistic regularization and restricted tree depth and leaf sizes. Use early stopping inside neural training folds. Rank by mean macro F1, then ROC-AUC.",
    "Model Evaluation":"Refit the winning tuned forest on all eligible development rides. Freeze the 0.50 threshold and evaluate on August against always predicting Member.",
    "Explainable AI":"Shuffle grouped inputs on development rides for global importance. Change one input per prediction to explore local sensitivity.",
    "Deployment":"Streamlit loads the frozen artifacts locally. Inputs and history stay in the current session. No training service is required."
}


def render():
    title("About RideSense AI","Intelligent Bike Sharing Analytics & Rider Prediction")
    insight("Can duration, starting hour, weekday and bicycle type help identify whether a completed Chicago ride belonged to a <strong>Member</strong> or a <strong>Casual</strong> rider?")
    st.write("This supervised binary classification project explores historical records with missing membership labels. The goal is to outperform a majority-class baseline on accuracy and macro F1 while making errors visible to transport analysts.")
    config = schema()
    st.markdown(f'[Divvy system data]({config["data_source"]}) · [Divvy Data License Agreement]({config["license_url"]})')
    with panel("lifecycle"):
        st.subheader("Machine learning lifecycle")
        stages = list(STAGES)
        position = st.session_state.get("stage",0)
        for start in range(0,12,4):
            for i,col in enumerate(st.columns(4),start):
                if col.button(f"{i+1:02d}  {stages[i]}",type="primary" if i==position else "secondary",width="stretch",
                              on_click=choose,args=(i,)):
                    position = i
        st.progress((position+1)/12)
        st.write(STAGES[stages[position]])
    st.subheader("Limits and next steps")
    st.write("Duration becomes available after a ride ends. Similar travel patterns, unknown repeat riders and a single summer limit generalization. Test other seasons, examine route features and reserve separate data for calibration before interpreting scores as probabilities.")
    st.caption("Python · Streamlit · Pandas · NumPy · scikit-learn · joblib · TensorFlow / Keras · Plotly · PyDeck")
    team = json.loads((ROOT/"config/team.json").read_text(encoding="utf8"))
    credits = [team.get("university"),team.get("course"),*team.get("members",[])]
    if any(credits):
        st.subheader("Project team")
        st.text(" · ".join(filter(None,credits)))


def choose(index):
    st.session_state.stage = index
