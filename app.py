# app.py — Real-Time AQI Calculator (Streamlit) — reads secrets from st.secrets
import streamlit as st
import boto3
import json
import pandas as pd
import numpy as np
from datetime import datetime

# ---------------- CONFIG ----------------
REGION = st.secrets.get("AWS_DEFAULT_REGION", "ap-south-1")
ENDPOINT = st.secrets.get("SAGEMAKER_ENDPOINT")  # must be set in Streamlit secrets

# Create boto3 session using credentials available in environment or Streamlit secrets
session = boto3.Session(
    aws_access_key_id=st.secrets.get("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=st.secrets.get("AWS_SECRET_ACCESS_KEY"),
    aws_session_token=st.secrets.get("AWS_SESSION_TOKEN"),  # optional
    region_name=REGION
)
runtime = session.client("sagemaker-runtime", region_name=REGION)

# AQI category helper (CPCB simplified)
def aqi_category(aqi):
    if aqi <= 50: return ("Good", "#2E8B57")
    if aqi <= 100: return ("Satisfactory", "#87CEEB")
    if aqi <= 200: return ("Moderate", "#FFD700")
    if aqi <= 300: return ("Poor", "#FF8C00")
    if aqi <= 400: return ("Very Poor", "#FF4500")
    return ("Severe", "#8B0000")

st.set_page_config(page_title="AQI Calculator", layout="wide")
st.title("Real-time AQI Calculator (Demo)")

# Layout
left, right = st.columns([1, 2])

with left:
    st.subheader("Input pollutant values")
    city = st.selectbox("City", ["Chennai","Delhi","Mumbai","Bangalore","Hyderabad"])
    pm25 = st.slider("PM2.5 (µg/m³)", 0.0, 500.0, 55.0, step=0.1)
    pm10 = st.slider("PM10 (µg/m³)", 0.0, 1000.0, 120.0, step=0.1)
    no2 = st.slider("NO₂ (µg/m³)", 0.0, 500.0, 80.0, step=0.1)
    so2 = st.slider("SO₂ (µg/m³)", 0.0, 600.0, 90.0, step=0.1)
    co = st.slider("CO (mg/m³)", 0.0, 10.0, 1.2, step=0.01)
    o3 = st.slider("O₃ (µg/m³)", 0.0, 1000.0, 100.0, step=0.1)

    today = datetime.utcnow()
    year = st.number_input("Year", value=today.year, step=1)
    month = st.number_input("Month", min_value=1, max_value=12, value=today.month, step=1)
    day = st.number_input("Day", min_value=1, max_value=31, value=today.day, step=1)
    dayofweek = st.selectbox("Day of week (0=Mon)", list(range(7)), index=today.weekday())

    run_predict = st.button("Calculate AQI")

with right:
    st.subheader("Recent AQI sample & info")
    st.write("This demo calls your SageMaker endpoint for predictions. Use the left panel to input pollutant values.")
    show_sample = st.button("Show a small recent AQI sample from S3 (optional)")

    if show_sample:
        try:
            s3 = session.client("s3")
            bucket = st.secrets.get("S3_BUCKET", "prantor-ml-data")
            key = st.secrets.get("SAMPLE_KEY", "sample_recent_aqi.csv")
            obj = s3.get_object(Bucket=bucket, Key=key)
            df_recent = pd.read_csv(obj['Body'])
            df_recent['Date'] = pd.to_datetime(df_recent['Date'])
            df_recent = df_recent.sort_values('Date').set_index('Date')
            st.line_chart(df_recent['AQI'])
        except Exception as e:
            st.error("No sample_recent_aqi.csv found in S3 / or access denied.")
            st.write("Error:", e)

# Prediction
if run_predict:
    if ENDPOINT is None:
        st.error("SAGEMAKER_ENDPOINT secret not set. Set it in Streamlit secrets.")
    else:
        payload = {"inputs": [
            {"PM2.5": float(pm25),"PM10": float(pm10),"NO2": float(no2),
             "SO2": float(so2),"CO": float(co),"O3": float(o3),
             "year": int(year),"month": int(month),"day": int(day),"dayofweek": int(dayofweek),
             "City": city}
        ]}
        try:
            with st.spinner("Calling SageMaker endpoint..."):
                resp = runtime.invoke_endpoint(
                    EndpointName=ENDPOINT,
                    ContentType="application/json",
                    Body=json.dumps(payload)
                )
            result = json.loads(resp['Body'].read())
            pred = result.get("predictions", [None])[0]
            if pred is None:
                st.error("No prediction returned from endpoint.")
            else:
                cat, color = aqi_category(pred)
                st.markdown(f"### Predicted AQI: **{pred:.1f}**")
                st.markdown(f"<div style='background:{color};padding:12px;color:white;border-radius:6px'>{cat}</div>", unsafe_allow_html=True)
                st.success("Invocation successful.")
        except Exception as e:
            st.error(f"Invocation failed: {e}")
            st.write("Make sure SAGEMAKER_ENDPOINT is the correct endpoint name and your IAM user has sagemaker:InvokeEndpoint permission.")
