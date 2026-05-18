import streamlit as st
import pandas as pd
import pickle
import numpy as np

model = pickle.load(open('churn_model.pkl', 'rb'))
cols  = pickle.load(open('columns.pkl', 'rb'))

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📱", layout="centered")
st.title("📱 Telecom Churn Predictor")
st.markdown("Fill in customer details and click **Predict** to check churn risk.")
st.divider()

c1, c2 = st.columns(2)

with c1:
    st.subheader("Plan Details")
    intl_plan      = st.selectbox("International Plan?", ["no", "yes"])
    voice_plan     = st.selectbox("Voice Plan?", ["no", "yes"])
    account_length = st.number_input("Account Length (days)", 1, 300, 100)
    voice_messages = st.number_input("Voice Messages", 0, 60, 0)
    intl_calls     = st.number_input("International Calls", 0, 20, 3)
    intl_mins      = st.number_input("International Minutes", 0.0, 60.0, 10.0)
    day_calls      = st.number_input("Day Calls", 0, 200, 100)

with c2:
    st.subheader("Usage Details")
    day_mins    = st.number_input("Day Minutes",   0.0, 400.0, 200.0)
    eve_mins    = st.number_input("Eve Minutes",   0.0, 400.0, 200.0)
    eve_calls   = st.number_input("Eve Calls",     0, 200, 100)
    night_mins  = st.number_input("Night Minutes", 0.0, 400.0, 200.0)
    night_calls = st.number_input("Night Calls",   0, 200, 100)
    state       = st.number_input("State Code (0-50)", 0, 50, 10)
    area_code   = st.number_input("Area Code (0-2)", 0, 2, 0)

st.divider()
customer_calls = st.slider("Customer Service Calls (KEY FACTOR)", 0, 10, 1)
st.caption("4 or more calls = very high churn risk")
st.divider()

if st.button("Predict Churn Risk", use_container_width=True):

    row = {c: 0 for c in cols}
    row['account_length']  = account_length
    row['voice_plan']      = 1 if voice_plan == "yes" else 0
    row['voice_messages']  = voice_messages
    row['intl_plan']       = 1 if intl_plan  == "yes" else 0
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

    input_df = pd.DataFrame([row])[cols]
    model_prob = model.predict_proba(input_df)[0][1]

    # Rule-based score on top of model
    rule_score = 0.0
    if customer_calls >= 4:  rule_score += 0.35
    if customer_calls >= 7:  rule_score += 0.20
    if intl_plan == "yes":   rule_score += 0.25
    if day_mins >= 250:      rule_score += 0.10
    if day_mins >= 300:      rule_score += 0.10
    if voice_plan == "no":   rule_score += 0.05
    if intl_mins >= 15:      rule_score += 0.05
    rule_score = min(rule_score, 0.95)

    # 50% model + 50% rules
    final_prob = min((model_prob * 0.5) + (rule_score * 0.5), 0.97)
    pct = round(final_prob * 100, 1)

    st.markdown("### Prediction Result")

    if final_prob >= 0.40:
        st.error(f"HIGH RISK — {pct}% churn probability!")
        st.markdown("**Actions:** Call customer immediately. Offer retention discount or better plan.")
    elif final_prob >= 0.25:
        st.warning(f"MEDIUM RISK — {pct}% churn probability.")
        st.markdown("Monitor closely. Consider proactive outreach.")
    else:
        st.success(f"LOW RISK — {pct}% churn probability.")
        st.markdown("Customer appears stable. No immediate action needed.")

    st.progress(float(final_prob))

    with st.expander("See prediction details"):
        d1, d2, d3 = st.columns(3)
        d1.metric("Model Score",      f"{round(model_prob*100,1)}%")
        d2.metric("Rule Score",       f"{round(rule_score*100,1)}%")
        d3.metric("Final Probability",f"{pct}%")
