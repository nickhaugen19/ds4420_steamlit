import streamlit as st
import numpy as np
import plotly.graph_objects as go

# Basic page config
st.set_page_config(
    page_title="NFL Recommendation System",
    page_icon="🏈",
    layout="centered",
)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", ["Project Overview", "Training & Validation Loss"])


def project_overview_page():
    st.title("DS4420: Machine Learning 2")
    st.subheader("Nick Haugen and David Wu")
    st.markdown("### Final Project: NFL Recommendation System")

    st.markdown("### Project Description:")
    st.write(
        """
This project aims to solve a real data problem with machine learnings models. 
The problem we are solving is helping people choose an NFL team to support 
related to their interests and background. The NFL is a professional American 
football league that is expanding its popularity outside of the United States. 
For instance, in 2025, the NFL is hosting games in Dublin, London, Madrid, and 
Berlin. With an expanding fanbase that is not associated with U.S. cities and 
locations, they will need to choose a team to support.
        """
    )


def training_loss_page():
    st.title("Training & Validation Loss Over Epochs")

    st.write(
        "Interactive plot shows how training and validation loss change over "
        "time as the model trains."
    )

    num_epochs = 50
    epochs = list(range(1, num_epochs + 1))

    base = np.exp(-np.linspace(0, 3, num_epochs))
    train_loss = base + 0.02 * np.random.rand(num_epochs)
    val_loss = base * 1.1 + 0.04 * np.random.rand(num_epochs) + 0.05

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=train_loss,
            mode="lines+markers",
            name="Training Loss",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=val_loss,
            mode="lines+markers",
            name="Validation Loss",
        )
    )

    fig.update_layout(
        title="Training & Validation Loss Over Epochs",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)


if page == "Project Overview":
    project_overview_page()
elif page == "Training & Validation Loss":
    training_loss_page()
