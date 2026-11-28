from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "fraud_detection_pipeline.pkl"

st.set_page_config(page_title="Fraud Detection App", page_icon="🛡️")
st.title("Fraud Detection Prediction App")
st.markdown("Enter the transaction details below and click **Predict**.")
st.divider()

if not MODEL_PATH.exists():
    st.error(
        "Model file `fraud_detection_pipeline.pkl` was not found. "
        "Please run the training notebook first and place the generated `.pkl` "
        "file in the same directory as `fraud_detection.py`."
    )
    st.stop()


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


model = load_model(MODEL_PATH)

transaction_type = st.selectbox(
    "Transaction Type",
    ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
)
amount = st.number_input("Amount", min_value=0.0, value=1000.0)
oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0)
newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=9000.0)
oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0)
newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0)

if st.button("Predict"):
    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }])

    prediction = int(model.predict(input_data)[0])
    st.subheader(f"Prediction: `{prediction}`")

    if prediction == 1:
        st.error("This transaction may be fraudulent.")
    else:
        st.success("This transaction looks legitimate (not fraud).")
