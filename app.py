import os
import requests
import streamlit as st
import torch
import joblib
import pandas as pd

from src.model import CarPriceModel


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AutoValue | Car Price Predictor",
    layout="wide"
)


# ---------------- CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #101820;
    color: #F4F6F8;
}

[data-testid="stSidebar"] {
    background-color: #17232E;
}

[data-testid="stSidebar"] * {
    color: #F4F6F8 !important;
}

.main-title {
    font-size: 38px;
    font-weight: 700;
    color: #FFFFFF !important;
    margin-bottom: 8px;
}

.subtitle {
    color: #B8C5D1 !important;
    font-size: 16px;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

.stSelectbox label,
.stTextInput label,
.stNumberInput label {
    color: #E8EEF3 !important;
    font-weight: 600 !important;
    font-size: 15px !important;
}

.stSelectbox div[data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input {
    background-color: #F4F6F8 !important;
    color: #17232E !important;
    border-radius: 9px !important;
}

.stSelectbox div[data-baseweb="select"] span {
    color: #17232E !important;
}

[data-baseweb="popover"] {
    background-color: #F4F6F8 !important;
}

[data-baseweb="popover"] * {
    color: #17232E !important;
}

.stButton > button {
    background-color: #20A77A !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 12px 20px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #17845F !important;
}

.result-card {
    background-color: #1D303C;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #35505F;
    margin-top: 20px;
}

.result-card h3 {
    color: #E8EEF3 !important;
}

.price {
    font-size: 32px;
    font-weight: bold;
    color: #49D6A0 !important;
}

[data-testid="stMetric"] {
    background-color: #1D303C;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #35505F;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

p, li {
    color: #D5DEE6;
}

.block-container {
    padding-top: 3rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


# ---------------- CURRENCY CONVERSION ----------------

@st.cache_data(ttl=3600)
def get_exchange_rate():

    response = requests.get(
        "https://open.er-api.com/v6/latest/INR",
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    if data.get("result") != "success":
        raise ValueError("Exchange rate service unavailable.")

    rate = float(data["rates"]["PKR"])

    if rate <= 0:
        raise ValueError("Invalid exchange rate.")

    return rate


# ---------------- LOAD MODEL AND DATA ----------------

@st.cache_resource
def load_model():

    required_files = [
        "data/car_data.csv",
        "models/best_model.pth",
        "models/preprocessor.pkl",
        "models/target_scaler.pkl"
    ]

    for file in required_files:

        if not os.path.exists(file):
            raise FileNotFoundError(
                f"Required file missing: {file}"
            )

        if os.path.getsize(file) == 0:
            raise ValueError(
                f"File is empty: {file}"
            )

    df = pd.read_csv("data/car_data.csv")
    df = df.drop_duplicates()

    preprocessor = joblib.load(
        "models/preprocessor.pkl"
    )

    target_scaler = joblib.load(
        "models/target_scaler.pkl"
    )

    sample = df.drop(
        columns=["Selling_Price"]
    ).iloc[[0]]

    input_size = preprocessor.transform(sample).shape[1]

    model = CarPriceModel(
        input_size=input_size,
        hidden_size=128,
        dropout_rate=0.3
    )

    model.load_state_dict(
        torch.load(
            "models/best_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model, preprocessor, target_scaler, df


# ---------------- SIDEBAR ----------------

st.sidebar.title("AUTOVALUE")

page = st.sidebar.radio(
    "Navigation",
    [
        "Price Prediction",
        "Model Performance",
        "About Project"
    ]
)


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">Used Car Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered vehicle valuation using PyTorch'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ---------------- LOAD APPLICATION RESOURCES ----------------

try:

    model, preprocessor, target_scaler, df = load_model()
    model_available = True

except Exception as error:

    model_available = False
    st.error(f"Application loading error: {error}")


# ---------------- GET EXCHANGE RATE ----------------

try:

    exchange_rate = get_exchange_rate()
    rate_available = True

except Exception:

    exchange_rate = None
    rate_available = False


# ---------------- PRICE PREDICTION ----------------

if page == "Price Prediction":

    st.subheader("Vehicle Information")

    if model_available:

        col1, col2 = st.columns(2)

        with col1:

            brand_options = sorted(
                df["Brand"].dropna().astype(str).unique().tolist()
            )

            brand = st.selectbox(
                "Car Brand",
                brand_options
            )

            brand_models = sorted(
                df.loc[
                    df["Brand"].astype(str) == brand,
                    "Model"
                ].dropna().astype(str).unique().tolist()
            )

            model_name = st.selectbox(
                "Car Model",
                brand_models
            )

            year = st.number_input(
                "Manufacturing Year",
                min_value=1980,
                max_value=2026,
                value=2020
            )

            km_driven = st.number_input(
                "Kilometers Driven",
                min_value=0,
                max_value=1000000,
                value=30000
            )

        with col2:

            fuel_options = sorted(
                df["Fuel"].dropna().astype(str).unique().tolist()
            )

            fuel = st.selectbox(
                "Fuel Type",
                fuel_options
            )

            seller_options = sorted(
                df["Seller_Type"].dropna().astype(str).unique().tolist()
            )

            seller_type = st.selectbox(
                "Seller Type",
                seller_options
            )

            transmission_options = sorted(
                df["Transmission"].dropna().astype(str).unique().tolist()
            )

            transmission = st.selectbox(
                "Transmission",
                transmission_options
            )

            owner_options = sorted(
                df["Owner"].dropna().astype(str).unique().tolist()
            )

            owner = st.selectbox(
                "Owner",
                owner_options
            )

        if st.button(
            "Predict Car Price",
           width="stretch"
        ):

            if not rate_available:

                st.error(
                    "Price prediction in PKR is currently unavailable. "
                    "Please try again later."
                )

            else:

                try:

                    input_data = pd.DataFrame([{
                        "Brand": brand,
                        "Model": model_name,
                        "Year": year,
                        "KM_Driven": km_driven,
                        "Fuel": fuel,
                        "Seller_Type": seller_type,
                        "Transmission": transmission,
                        "Owner": owner
                    }])

                    transformed = preprocessor.transform(
                        input_data
                    )

                    if hasattr(transformed, "toarray"):
                        transformed = transformed.toarray()

                    input_tensor = torch.tensor(
                        transformed,
                        dtype=torch.float32
                    )

                    with torch.no_grad():

                        prediction_scaled = model(
                            input_tensor
                        ).numpy()

                    predicted_inr = float(
                        target_scaler.inverse_transform(
                            prediction_scaled
                        )[0][0]
                    )

                    if predicted_inr <= 0:

                        st.error(
                            "The model generated an invalid price."
                        )

                    else:

                        # Internal conversion into PKR

                        predicted_pkr = (
                            predicted_inr * exchange_rate
                        )

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <h3>Estimated Car Price</h3>
                                <div class="price">
                                    PKR {predicted_pkr:,.0f}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.subheader("Model Evaluation Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        "127,004.88 INR"
    )

    col2.metric(
        "RMSE",
        "253,097.99 INR"
    )

    col3.metric(
        "R² Score",
        "0.7761"
    )

    if os.path.exists("reports/loss_curve.png"):

        st.subheader("Training and Validation Loss")

        st.image(
            "reports/loss_curve.png",
            width="stretch"
        )


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.subheader("About AutoValue")

    st.write("""
    AutoValue predicts used car prices using a PyTorch
    neural network.

    **Technologies:**

    - Python
    - PyTorch
    - Scikit-learn
    - MLflow
    - Streamlit

    **Model Architecture:** Neural Network

    **Optimizer:** Adam

    **Loss Function:** Mean Squared Error
    """)