
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "best_random_forest_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "label_encoder_weather.pkl", "rb") as f:
        weather_encoder = pickle.load(f)

    with open(BASE_DIR / "label_encoder_traffic.pkl", "rb") as f:
        traffic_encoder = pickle.load(f)

    return model, weather_encoder, traffic_encoder


try:
    model, weather_encoder, traffic_encoder = load_artifacts()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


FEATURES = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
    "Weather",
    "Traffic_Level"
]


# Validate model features
if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != FEATURES:
        st.error("Model feature names do not match.")
        st.stop()

if model.n_features_in_ != len(FEATURES):
    st.error("Incorrect number of model features.")
    st.stop()


# CSS
st.markdown("""
<style>
.stApp {
    background-color: #0b1020;
    color: white;
}
.hero {
    background: linear-gradient(120deg,#172b4d,#4b315e);
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 34px;
}
.hero p {
    color: #d1dcf2;
}
div[data-testid="stMetric"] {
    background: #151f35;
    padding: 15px;
    border-radius: 15px;
}
.result {
    background: linear-gradient(135deg,#183d3b,#172e3d);
    border: 1px solid #2c7770;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}
.result h1 {
    font-size: 55px;
    color: white;
}
.stButton button {
    width: 100%;
    height: 48px;
    background: linear-gradient(90deg,#5578ed,#8260d9);
    color: white;
    border-radius: 12px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown("""
<div class="hero">
    <h1>🍔 Food Delivery Time Predictor</h1>
    <p>Predict delivery time using Machine Learning.</p>
</div>
""", unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.title("🍽️ Delivery Details")
    st.write("Random Forest Regressor")
    st.write("Prediction: Delivery Time")
    st.divider()
    st.caption("Order ID is excluded from prediction.")


# Input section
st.subheader("Configure Your Delivery")

with st.form("delivery_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📍 Route Details")

        distance = st.number_input(
            "Delivery Distance (km)",
            min_value=0.1,
            max_value=100.0,
            value=5.0,
            step=0.1
        )

        preparation = st.number_input(
            "Preparation Time (minutes)",
            min_value=1,
            max_value=180,
            value=15
        )

        courier_experience = st.number_input(
            "Courier Experience (years)",
            min_value=0.0,
            max_value=60.0,
            value=2.0,
            step=0.5
        )

    with col2:
        st.markdown("### 🌦️ Conditions")

        weather = st.selectbox(
            "Weather",
            weather_encoder.classes_.tolist()
        )

        traffic = st.selectbox(
            "Traffic Level",
            traffic_encoder.classes_.tolist()
        )

        time_of_day = st.selectbox(
            "Time of Day",
            ["Morning", "Afternoon", "Evening", "Night"]
        )

        vehicle_type = st.selectbox(
            "Vehicle Type",
            ["Bike", "Scooter", "Car"]
        )

    submitted = st.form_submit_button("⚡ Predict Delivery Time")


# Prediction
if submitted:

    try:
        weather_encoded = weather_encoder.transform([weather])[0]
        traffic_encoded = traffic_encoder.transform([traffic])[0]

        input_data = pd.DataFrame(
            [[
                distance,
                preparation,
                courier_experience,
                weather_encoded,
                traffic_encoded
            ]],
            columns=FEATURES
        )

        prediction = float(model.predict(input_data)[0])

        st.divider()
        st.subheader("Your Prediction")

        st.markdown(f"""
        <div class="result">
            <p>ESTIMATED DELIVERY TIME</p>
            <h1>{prediction:.1f}</h1>
            <p>Minutes</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("### 📊 Delivery Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric("Distance", f"{distance:.1f} km")
        c2.metric("Preparation", f"{preparation} min")
        c3.metric("Traffic", traffic)

        st.write("### Additional Information")

        c1, c2 = st.columns(2)

        c1.info(f"Weather: {weather}")
        c2.info(f"Vehicle: {vehicle_type}")

        st.caption(f"Time of day: {time_of_day}")

        st.success("Prediction generated successfully!")

        st.caption(
            "This is an estimated delivery time, not a guarantee."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

else:
    st.info(
        "Enter delivery details and click Predict Delivery Time."
    )


st.divider()

st.caption(
    "Food Delivery Time Prediction | Random Forest | Streamlit"
)