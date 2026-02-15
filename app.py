import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(page_title="Heart Disease Prediction App", layout="wide")

st.title("❤️ Heart Disease Prediction App")

st.write("Upload a test CSV file (without target column) to generate predictions.")

# -------------------------------
# Load Saved Test Data (for metrics)
# -------------------------------
X_test_saved = joblib.load("model/X_test.pkl")
y_test_saved = joblib.load("model/y_test.pkl")

# -------------------------------
# File Upload
# -------------------------------
uploaded_file = st.file_uploader("Upload Test CSV", type=["csv"])

# -------------------------------
# Model Selection
# -------------------------------
model_option = st.selectbox(
    "Select Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    ]
)

# -------------------------------
# Load Scaler
# -------------------------------
scaler = joblib.load("model/scaler.pkl")

# -------------------------------
# When File is Uploaded
# -------------------------------
if uploaded_file is not None:

    # Read uploaded CSV
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(data.head())

    # Scale data
    data_scaled = scaler.transform(data)

    # -------------------------------
    # Load Selected Model
    # -------------------------------
    if model_option == "Logistic Regression":
        model = joblib.load("model/logistic.pkl")
    elif model_option == "Decision Tree":
        model = joblib.load("model/dt.pkl")
    elif model_option == "KNN":
        model = joblib.load("model/knn.pkl")
    elif model_option == "Naive Bayes":
        model = joblib.load("model/nb.pkl")
    elif model_option == "Random Forest":
        model = joblib.load("model/rf.pkl")
    else:
        model = joblib.load("model/xgb.pkl")

    # -------------------------------
    # Predictions on Uploaded Data
    # -------------------------------
    predictions = model.predict(data_scaled)

    st.subheader("Predictions")
    prediction_df = pd.DataFrame(predictions, columns=["Predicted Target"])
    st.dataframe(prediction_df)

    # -------------------------------
    # Evaluation Metrics (on saved test data)
    # -------------------------------
    y_pred_test = model.predict(X_test_saved)
    y_prob_test = model.predict_proba(X_test_saved)[:, 1]

    accuracy = accuracy_score(y_test_saved, y_pred_test)
    precision = precision_score(y_test_saved, y_pred_test)
    recall = recall_score(y_test_saved, y_pred_test)
    f1 = f1_score(y_test_saved, y_pred_test)
    auc = roc_auc_score(y_test_saved, y_prob_test)
    mcc = matthews_corrcoef(y_test_saved, y_pred_test)

    st.subheader("📊 Evaluation Metrics (On Test Dataset)")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.4f}")
    col1.metric("AUC Score", f"{auc:.4f}")

    col2.metric("Precision", f"{precision:.4f}")
    col2.metric("Recall", f"{recall:.4f}")

    col3.metric("F1 Score", f"{f1:.4f}")
    col3.metric("MCC", f"{mcc:.4f}")

    # -------------------------------
    # Confusion Matrix
    # -------------------------------
    st.subheader("🔍 Confusion Matrix")

    cm = confusion_matrix(y_test_saved, y_pred_test)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig)

else:
    st.info("Please upload a CSV file to start prediction.")
