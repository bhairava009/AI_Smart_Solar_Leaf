import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from cnn_classifier import SolarAIClassifier
from pso_optimizer import ParticleSwarmOptimizer
from physics_model import compute_physics_metrics


@st.cache_data
def load_dataset(dataset_path: Path) -> pd.DataFrame:
    return pd.read_csv(dataset_path)


@st.cache_resource
def load_model(model_path: Path):
    classifier = SolarAIClassifier(model_path=str(model_path))
    classifier.load_model()
    return classifier


def build_sample_from_inputs():
    env = st.sidebar.selectbox(
        "Synthetic Environment",
        ["Direct Sunlight", "Cloudy Weather", "Partial Shade", "Indoor LED", "Indoor Fluorescent"],
    )
    light = st.sidebar.slider("Light Intensity (W/m²)", 0.0, 1200.0, 620.0, step=5.0)
    temp = st.sidebar.slider("Temperature (°C)", -5.0, 50.0, 25.0, step=0.5)
    humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 45.0, step=1.0)
    spectra = st.sidebar.slider("Spectral Condition", 0.20, 1.0, 0.72, step=0.01)
    angle = st.sidebar.slider("Solar Angle (°)", 0.0, 90.0, 35.0, step=1.0)

    return {
        "environment_class": env,
        "light_intensity": float(light),
        "temperature": float(temp),
        "humidity": float(humidity),
        "spectral_condition": float(spectra),
        "solar_angle": float(angle),
    }


def render_prediction_section(classifier, sample):
    st.header("AI Prediction Summary")
    st.write("### Input Conditions")
    st.json(sample)

    prediction = classifier.predict(np.array(
        [
            sample["light_intensity"],
            sample["temperature"],
            sample["humidity"],
            sample["spectral_condition"],
            sample["solar_angle"],
        ]
    ))

    st.write("### Model Predictions")
    st.metric("Predicted Environment", prediction["environment_class"])
    st.metric("Predicted Optimal Angle", f"{prediction['predicted_angle']:.2f}°")
    st.metric("Predicted Efficiency", f"{prediction['predicted_efficiency']:.3f}")
    st.metric("Predicted Power", f"{prediction['predicted_power']:.3f} W")
    return prediction


def render_optimization_section(sample, prediction):
    st.header("Optimization Comparison")
    optimizer = ParticleSwarmOptimizer()
    optimization = optimizer.compare_passive_vs_optimized(sample)

    baseline = optimization["baseline"]
    optimized = optimization["optimized"]

    cols = st.columns(2)
    cols[0].metric("Baseline Power", f"{baseline['power']:.3f} W")
    cols[0].metric("Baseline Efficiency", f"{baseline['efficiency']:.3f}")
    cols[1].metric("Optimized Power", f"{optimized['optimized_power']:.3f} W")
    cols[1].metric("Optimized Efficiency", f"{optimized['optimized_efficiency']:.3f}")

    fig = px.bar(
        x=["Baseline", "Optimized"],
        y=[baseline["power"], optimized["optimized_power"]],
        labels={"x": "System Mode", "y": "Power Output (W)"},
        title="Passive vs AI-Optimized Power Output",
        color=["Baseline", "Optimized"],
    )
    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        x=["Baseline", "Optimized"],
        y=[baseline["efficiency"], optimized["optimized_efficiency"]],
        labels={"x": "System Mode", "y": "Photovoltaic Efficiency"},
        title="Passive vs AI-Optimized Efficiency",
        color=["Baseline", "Optimized"],
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.write("### Optimization Strategy")
    st.write(
        f"The PSO engine searched for a better solar angle and voltage setting to improve energy conversion under the selected synthetic scenario."
    )

    return optimization


def app():
    st.set_page_config(
        page_title="AI-Optimized Smart Solar Leaf",
        layout="wide",
    )
    st.title("AI-Optimized Smart Solar Leaf System")
    st.write(
        "A synthetic photovoltaic simulation platform combining environmental AI, physics-based performance modelling, and optimization." 
    )

    dataset_path = ROOT_DIR / "dataset" / "solar_environment_dataset.csv"
    model_path = ROOT_DIR / "models" / "cnn_model.keras"

    if not dataset_path.exists() or not model_path.exists():
        st.error(
            "Dataset or trained model not found. Run `python simulation_engine.py` first to generate the dataset and train the model."
        )
        return

    df = load_dataset(dataset_path)
    classifier = load_model(model_path)

    sample = build_sample_from_inputs()
    prediction = render_prediction_section(classifier, sample)
    optimization = render_optimization_section(sample, prediction)

    st.sidebar.markdown("---")
    st.sidebar.write("### Dataset Preview")
    st.sidebar.dataframe(df.sample(5))


if __name__ == "__main__":
    app()
