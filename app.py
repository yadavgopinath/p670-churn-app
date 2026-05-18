import streamlit as st
import pandas as pd
import pickle
import numpy as np

# ── Load model and columns ──
model = pickle.load(open('churn_model.pkl', 'rb'))
cols  = pickle.load(open('columns.pkl', 'rb'))

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📱", layout="centered")

st.title("📱 Telecom Churn Predictor")
st.markdown("Fill in customer details below and click **Predict** to check churn risk.")
st.divider()

c1, c2 = st.columns(2)

with c1:
    st.subheader("📋 Plan Details")
    intl_plan      = st.selectbox("International Plan?", ["no", "yes"])
    voice_plan     = st.selectbox("Voice Plan?", ["no", "yes"])
    account_length = st.number_input("Account Length (days)", min_value=1, max_value=300, value=100)
    voice_messages = st.number_input("Voice Messages", min_value=0, max_value=60, value=0)
    intl_calls     = st.number_input("International Calls", min_value=0, max_value=20, value=3)
    intl_mins      = st.number_input("International Minutes", min_value=0.0, max_value=60.0, value=10.0)
    day_calls      = st.number_input("Day Calls", min_value=0, max_value=200, value=100)

with c2:
    st.subheader("📞 Usage Details")
    day_mins   = st.number_input("Day Minutes",   min_value=0.0, max_value=400.0, value=200.0)
    eve_mins   = st.number_input("Eve Minutes",   min_value=0.0, max_value=400.0, value=200.0)
    eve_calls  = st.number_input("Eve Calls",     min_value=0, max_value=200, value=100)
    night_mins = st.number_input("Night Minutes", min_value=0.0, max_value=400.0, value=200.0)
    night_calls= st.number_input("Night Calls",   min_value=0, max_value=200, value=100)
    state      = st.number_input("State Code (0-50)", min_value=0, max_value=50, value=10)
    area_code  = st.number_input("Area Code (0-2)", min_value=0, max_value=2, value=0)

st.divider()
customer_calls = st.slider("📞 Customer Service Calls (KEY FACTOR)", min_value=0, max_value=10, value=1)
st.caption("⚠️ 4 or more calls = very high churn risk")
st.divider()

if st.button("🔍 Predict Churn Risk", use_container_width=True):

    # Build input with ALL possible columns set to 0 first
    row = {c: 0 for c in cols}

    # Fill in the values
    row['account_length']  = account_length
    row['voice_plan']      = 1 if voice_plan == "yes" else 0
    row['voice_messages']  = voice_messages
    row['intl_plan']       = 1 if intl_plan == "yes" else 0
    row['intl_mins']       = intl_mins
    row['intl_calls']      = intl_calls
    row['day_mins']        = day_mins
    row['day_calls']       = day_calls
    row['eve_mins']        = eve_mins
    row['eve_calls']       = eve_calls
    row['night_mins']      = night_mins
    row['night_calls']     = night_calls
    row['customer_calls']  = customer_calls
    row['state']           = state
    row['area_code']       = area_code

    # Create DataFrame in exact column order
    input_df = pd.DataFrame([row])[cols]

    # Predict
    prob     = model.predict_proba(input_df)[0][1]
    pct      = round(prob * 100, 1)

    # Lower threshold to 0.3 so more high risk cases are caught
    threshold = 0.30

    st.markdown("### 🎯 Prediction Result")

    if prob >= threshold:
        st.error(f"🚨 **HIGH RISK** — {pct}% churn probability!")
        st.markdown(f"""
        **Recommended Actions:**
        - Call this customer immediately
        - Offer a retention discount or plan upgrade
        - Escalate to retention team
        """)
    else:
        st.success(f"✅ **LOW RISK** — {pct}% churn probability.")
        st.markdown("Customer appears stable. No immediate action needed.")

    # Show probability bar
    st.markdown("**Churn Probability Meter:**")
    st.progress(prob)

    # Debug info
    with st.expander("See input details"):
        st.dataframe(input_df)
