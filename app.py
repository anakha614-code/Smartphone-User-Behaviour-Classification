import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="User Behavior Predictor",
    page_icon="📱",
    layout="centered"
)

# Application title
st.title("📱 Smartphone User Behavior Classifier")
st.write(
    "Enter smartphone usage details to predict User Behavior Class."
)


# Load model and scaler
@st.cache_resource
def load_assets():

    with open("user_behavior_model (2).pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler (1).pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


# Load assets safely
try:
    model, scaler = load_assets()
    assets_loaded = True

except FileNotFoundError:
    st.error("Model or scaler file not found! Check file names.")
    assets_loaded = False

except Exception as e:
    st.error(f"Model Loading Error: {e}")
    assets_loaded = False


# Main application
if assets_loaded:

    st.subheader("👤 User Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        app_usage = st.number_input(
            "App Usage (min/day)",
            min_value=0.0,
            max_value=1440.0,
            value=300.0
        )

    with col2:
        data_usage = st.number_input(
            "Data Usage (MB/day)",
            min_value=0.0,
            max_value=50000.0,
            value=1250.0
        )

    with col3:
        age = st.number_input(
            "Age",
            min_value=1.0,
            max_value=120.0,
            value=35.0
        )

    # Prediction button
    if st.button("🔮 Classify User Behavior", type="primary"):

        input_df = pd.DataFrame(
            [[app_usage, data_usage, age]],
            columns=[
                'App Usage Time (min/day)',
                'Data Usage (MB/day)',
                'Age'
            ]
        )

        try:
            # Scale input data
            scaled_input = scaler.transform(input_df)

            # Predict user behavior
            prediction = model.predict(scaled_input)[0]

            st.markdown("---")
            st.subheader("📊 Prediction Results")

            st.metric(
                label="User Behavior Class",
                value=f"Class {prediction}"
            )

            st.success("Prediction completed successfully!")

            # Usage profile graph
            fig, ax = plt.subplots(figsize=(6, 3))

            categories = [
                'App Usage',
                'Data Usage',
                'Age'
            ]

            max_values = [600.0, 2500.0, 60.0]

            percentages = [
                min(100.0, (val / max_val) * 100)
                for val, max_val in zip(
                    [app_usage, data_usage, age],
                    max_values
                )
            ]

            # Bar chart without Seaborn
            ax.barh(
                categories,
                percentages,
                color="mediumseagreen"
            )

            ax.set_xlim(0, 100)
            ax.set_xlabel("Usage Scale (%)")
            ax.set_title("User Usage Profile")

            st.pyplot(fig)
            plt.close(fig)

        except Exception as e:
            st.error(f"Prediction Error: {e}")