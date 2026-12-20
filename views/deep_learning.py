import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from components.inputs import trip_controls
from components.ui import panel, stats, title, insight
from components.charts import chart, bars, MINT, VIOLET
from components.neural_network import architecture
from services.prediction_service import load, classify
from services.preprocessing import make_features, trip_input
from config.settings import ART, NN
from services.data_loader import result


def forward(trip):
    model, scaler = load(NN)
    x = scaler.transform(make_features(trip_input(*trip)))
    layers = [x.ravel()]
    for layer in model.layers:
        x = layer(x, training=False)
        layers.append(x.numpy().ravel())
    lines = []
    model.summary(print_fn=lines.append)
    return layers, "\n".join(lines)


def render():
    title("Deep Learning","Trace one completed ride through the saved TensorFlow / Keras classifier.")
    history = result("deep_training",False)
    stats(("Trainable parameters","3,201","Dense weights and biases",5),("Epochs",len(history),"Full development refit",2),
          ("Batch size","1,024","Maximum trips per batch",8),("Optimizer","Adam","Binary cross-entropy",4))
    names = ["Input","Hidden 1","Hidden 2","Hidden 3","Output"]
    with panel("network"):
        a,b = st.columns([3,1],vertical_alignment="center")
        focus = a.radio("Inspect a layer",names,horizontal=True,index=1)
        animate = b.toggle("Show signals",True)
        i = names.index(focus)
        architecture(i,animate)
        st.write(["The scaler standardizes eight numeric features using development statistics.",
                  "64 units combine the inputs. ReLU keeps positive values and sets negative values to zero.",
                  "32 units combine the first layer’s responses to represent interactions.",
                  "16 units summarize the preceding responses for the final decision.",
                  "A sigmoid converts one weighted sum into a Member score between zero and one."][i])
        st.caption("Illustrative signal animation with representative neurons. Labels give the actual layer widths.")
    a,b = st.columns([1,1.4])
    with a, panel("neuraltrip"):
        trip = trip_controls("network")
        if st.button("Run Neural Network",type="primary",width="stretch"):
            st.session_state.forward = (trip,*forward(trip))
    with b, panel("activations"):
        st.subheader("Live activations")
        if "forward" in st.session_state:
            previous,values,summary = st.session_state.forward
            score = float(values[-1][0])
            if previous != trip:
                st.warning("Showing the previous trip. Run again to refresh.")
            st.write(f"**{classify(score)}** · {score:.4f} uncalibrated Member score")
            from components.charts import plot
            plot(bars(pd.Series(values[i],index=range(1,len(values[i])+1)),focus+" unit","Value",MINT),"units")
            st.caption("Choose a layer above to inspect its values for this trip.")
        else:
            st.write("Run a trip to see the actual standardized inputs, every hidden unit and the output score.")
            st.caption("The neural model loads on demand.")
    with st.expander("TensorFlow / Keras model summary"):
        if "forward" in st.session_state:
            st.code(st.session_state.forward[2],language="text")
        else:
            st.table(pd.DataFrame({"Layer":["Input","Dense · ReLU","Dense · ReLU","Dense · ReLU","Dense · Sigmoid"],
                                   "Width":[8,64,32,16,1],"Parameters":[0,576,2080,528,17]}))
            st.caption("Run the network to print the loaded Keras summary.")
    st.subheader("Training history")
    for col,metric,color in zip(st.columns(2),["loss","accuracy"],[VIOLET,MINT]):
        fig = go.Figure(go.Scatter(x=history.index+1,y=history[metric],mode="lines+markers",line_color=color))
        fig.update_layout(xaxis_title="Epoch",yaxis_title=metric.title())
        with col:
            chart(metric,"Training "+metric,fig,"Full development refit")
    st.write("Forward propagation computes a score layer by layer. During training, backpropagation finds how each weight affects the loss. Adam uses those gradients to update the weights.")
    st.write("Each fold reserved its latest 15% of training dates for early stopping. Training ran for up to 15 epochs with patience 3 and restored the lowest validation loss weights. The median best epoch determined the final refit length.")
    if (ART/"learning_curves.png").exists():
        st.image(str(ART/"learning_curves.png"),caption="Last fold · internal validation loss and training loss. The full refit had no validation set.",width="stretch")
    else:
        st.info("Restore learning_curves.png for the last fold’s validation curves.")
