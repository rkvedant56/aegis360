
import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import os

# =====================================================
# AGS 247 — LOGISTICS & PREDICTIVE MAINTENANCE
# =====================================================

st.set_page_config(
    page_title="AGS 247",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
}
[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #263a55;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ AGS 247")
st.subheader("AI-Powered Logistics & Predictive Maintenance Intelligence")
st.caption(
    "Academic AI/ML decision-support prototype | "
    "Synthetic defence-logistics dataset"
)

MODEL_FILE = "AGS_247_models.joblib"
METADATA_FILE = "AGS_247_metadata.json"

# -----------------------------------------------------
# Load model files
# -----------------------------------------------------

@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_metadata():
    with open(METADATA_FILE, "r") as file:
        return json.load(file)

if not os.path.exists(MODEL_FILE):
    st.error("AGS_247_models.joblib is missing from the repository.")
    st.stop()

if not os.path.exists(METADATA_FILE):
    st.error("AGS_247_metadata.json is missing from the repository.")
    st.stop()

try:
    bundle = load_model_bundle()
    metadata = load_metadata()

    classifier = bundle["readiness_classifier"]
    regressor = bundle["spare_demand_regressor"]

    classifier_features = metadata["classifier_features"]
    regressor_features = metadata["regressor_features"]

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# -----------------------------------------------------
# Navigation
# -----------------------------------------------------

page = st.sidebar.radio(
    "APPLICATION MENU",
    [
        "Dashboard",
        "Readiness Risk Prediction",
        "Spare Parts Forecast",
        "Batch Analysis",
        "Model Performance",
        "About AGS 247"
    ]
)

st.sidebar.divider()
st.sidebar.success("Model package loaded")

# -----------------------------------------------------
# Dashboard
# -----------------------------------------------------

if page == "Dashboard":

    st.header("Fleet Intelligence Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Model", "XGBoost")
    col2.metric("Regression Model", "Lasso")
    col3.metric("Forecast Horizon", "30 Days")

    st.divider()

    st.markdown("### Intelligence capabilities")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        #### 🛡️ Fleet Readiness Risk

        - Predict readiness-risk class.
        - Estimate risk probability when supported.
        - Support maintenance prioritisation.
        """)

    with right:
        st.markdown("""
        #### 📦 Spare Parts Demand

        - Forecast 30-day spare demand.
        - Support inventory planning.
        - Provide downloadable predictions.
        """)

    st.info(
        "Upload a CSV containing the exact model input columns "
        "to generate predictions."
    )

    st.warning(
        "This application uses synthetic academic data. "
        "It is not an operational defence system."
    )

# -----------------------------------------------------
# Common CSV prediction function
# -----------------------------------------------------

def prediction_interface(show_both=True):

    st.markdown("### Upload input data")

    st.write(
        "Upload a CSV containing the original input variables "
        "used to train the models. Do not include target columns."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"],
        key="csv_" + page
    )

    if uploaded_file is None:
        st.info("Please upload a CSV file to continue.")
        return

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.error("The uploaded CSV is empty.")
            return

        st.markdown("### Uploaded data preview")
        st.dataframe(data.head(10), use_container_width=True)

        missing_classifier = [
            col for col in classifier_features
            if col not in data.columns
        ]

        missing_regressor = [
            col for col in regressor_features
            if col not in data.columns
        ]

        if show_both and (
            missing_classifier or missing_regressor
        ):
            st.error(
                "Some required model features are missing. "
                "Check the lists below."
            )
            if missing_classifier:
                st.write("Missing classifier columns:", missing_classifier)
            if missing_regressor:
                st.write("Missing regressor columns:", missing_regressor)
            return

        results = data.copy()

        # Readiness classification
        if show_both:
            X_class = data[classifier_features]
            risk_prediction = classifier.predict(X_class)

            results["Readiness_Risk_Prediction"] = risk_prediction

            if hasattr(classifier, "predict_proba"):
                probabilities = classifier.predict_proba(X_class)
                classes = list(classifier.classes_)

                positive_class = (
                    1 if 1 in classes else classes[-1]
                )
                positive_index = classes.index(positive_class)

                results["Estimated_Risk_Probability"] = (
                    probabilities[:, positive_index]
                )

        # Spare demand regression
        if show_both:
            X_reg = data[regressor_features]
            demand_prediction = regressor.predict(X_reg)

            results["Spare_Demand_Forecast_30D"] = demand_prediction

        st.success("Predictions generated successfully.")

        st.markdown("### Prediction results")

        st.dataframe(results, use_container_width=True)

        if show_both:
            c1, c2 = st.columns(2)

            c1.metric(
                "Records Analysed",
                len(results)
            )

            c2.metric(
                "Average Forecast Demand",
                f"{results['Spare_Demand_Forecast_30D'].mean():.2f}"
            )

            if "Estimated_Risk_Probability" in results.columns:
                st.markdown("### Estimated risk probability distribution")
                st.bar_chart(
                    results["Estimated_Risk_Probability"]
                )

            st.markdown("### Spare demand forecast distribution")
            st.bar_chart(
                results["Spare_Demand_Forecast_30D"]
            )

        csv_output = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv_output,
            file_name="AGS_247_Prediction_Results.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.write(
            "Check that the CSV contains the correct feature "
            "columns, data types and preprocessing format."
        )

# -----------------------------------------------------
# Readiness prediction
# -----------------------------------------------------

if page == "Readiness Risk Prediction":

    st.header("Readiness Risk Prediction")

    st.write(
        "Predict the readiness-risk category using the trained "
        "classification model."
    )

    st.write("Required input columns:")
    st.code(", ".join(classifier_features))

    uploaded = st.file_uploader(
        "Upload classifier input CSV",
        type=["csv"],
        key="classifier_upload"
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)

            missing = [
                c for c in classifier_features
                if c not in df.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                X = df[classifier_features]
                predictions = classifier.predict(X)

                output = df.copy()
                output["Readiness_Risk_Prediction"] = predictions

                if hasattr(classifier, "predict_proba"):
                    probabilities = classifier.predict_proba(X)
                    classes = list(classifier.classes_)
                    positive_class = 1 if 1 in classes else classes[-1]
                    idx = classes.index(positive_class)

                    output["Estimated_Risk_Probability"] = (
                        probabilities[:, idx]
                    )

                st.dataframe(output, use_container_width=True)

                st.download_button(
                    "Download Readiness Results",
                    output.to_csv(index=False).encode("utf-8"),
                    "AGS_247_Readiness_Results.csv",
                    "text/csv"
                )

        except Exception as error:
            st.error(str(error))

# -----------------------------------------------------
# Spare parts prediction
# -----------------------------------------------------

if page == "Spare Parts Forecast":

    st.header("30-Day Spare Parts Demand Forecast")

    st.write("Required input columns:")
    st.code(", ".join(regressor_features))

    uploaded = st.file_uploader(
        "Upload regression input CSV",
        type=["csv"],
        key="regression_upload"
    )

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)

            missing = [
                c for c in regressor_features
                if c not in df.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                X = df[regressor_features]
                forecast = regressor.predict(X)

                output = df.copy()
                output["Spare_Demand_Forecast_30D"] = forecast

                st.dataframe(output, use_container_width=True)

                st.metric(
                    "Average Forecast Demand",
                    f"{np.mean(forecast):.2f}"
                )

                st.download_button(
                    "Download Demand Forecast",
                    output.to_csv(index=False).encode("utf-8"),
                    "AGS_247_Spare_Demand_Forecast.csv",
                    "text/csv"
                )

        except Exception as error:
            st.error(str(error))

# -----------------------------------------------------
# Batch analysis
# -----------------------------------------------------

if page == "Batch Analysis":

    st.header("Batch Logistics Analysis")
    st.write(
        "Generate readiness-risk and spare-demand predictions "
        "for multiple records."
    )

    prediction_interface(show_both=True)

# -----------------------------------------------------
# Model performance
# -----------------------------------------------------

if page == "Model Performance":

    st.header("Model Performance & Evaluation")

    metrics = metadata.get("metrics", {})

    st.markdown("### Classification — XGBoost")

    classification = metrics.get("classification", {})

    if classification:
        st.dataframe(
            pd.DataFrame(
                list(classification.items()),
                columns=["Metric", "Reported Value"]
            ),
            use_container_width=True
        )

    st.markdown("### Regression — Lasso")

    regression = metrics.get("regression", {})

    if regression:
        st.dataframe(
            pd.DataFrame(
                list(regression.items()),
                columns=["Metric", "Reported Value"]
            ),
            use_container_width=True
        )

    st.caption(
        "These are reported evaluation metrics from the project "
        "metadata, not newly calculated validation results."
    )

# -----------------------------------------------------
# About
# -----------------------------------------------------

if page == "About AGS 247":

    st.header("About AGS 247")

    st.write(metadata.get("project_description", ""))

    st.markdown("### Dataset disclosure")

    st.info(metadata.get("dataset_disclosure", ""))

    st.markdown("### Model input features")

    st.write("Classifier features:")
    st.code(", ".join(classifier_features))

    st.write("Regression features:")
    st.code(", ".join(regressor_features))

    st.markdown("### Limitations")

    for item in metadata.get("limitations", []):
        st.write("• " + item)

st.divider()

st.caption(
    "AGS 247 | Predictive Logistics Intelligence | "
    "Academic Demonstration"
)
