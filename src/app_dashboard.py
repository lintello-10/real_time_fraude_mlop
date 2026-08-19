import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time
import random
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Banking Risk & Fraud Intelligence Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced Custom CSS for a professional SaaS / Fintech look
st.markdown("""
    <style>
    /* Global styling & background elements */
    .stApp {
        background-color: #0B0F19;
        color: #F8FAFC;
    }
    
    /* Metrics container styling */
    .stMetric {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Section Headers */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    /* Buttons styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    /* Custom cards for home screen */
    .card-box {
        background-color: #1E293B;
        padding: 30px;
        border-radius: 16px;
        border: 1px solid #334155;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
    }
    </style>
""", unsafe_allow_html=True)

API_URL = "https://real-time-fraude-mlop.onrender.com"

# --- State Management for Navigation ---
if "page" not in st.session_state:
    st.session_state.page = "home"

# --- Shared Main Title ---
st.title("🛡️ Enterprise Banking Risk & Fraud Command Center")
st.markdown("---")

# ==========================================
# PAGE 1: HOME / LANDING SCREEN
# ==========================================
if st.session_state.page == "home":
    st.markdown("### 🎯 Select Your Operational Mode")
    st.write("Welcome to the next-generation MLOps Fraud Detection platform. Choose an execution environment below:")
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("""
            <div class="card-box">
                <h2>🚀 Live Streaming Simulation</h2>
                <p style="color: #94A3B8; margin-bottom: 20px;">
                    Simulate real-time high-frequency transaction streams, monitor dynamic risk analysis graphs, and audit automated telemetry logs instantly.
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Launch Simulation Feed", use_container_width=True, type="primary"):
            try:
                requests.delete(f"{API_URL}/history/reset")
            except:
                pass
            st.session_state.page = "simulation"
            st.rerun()
            
    with col2:
        st.markdown("""
            <div class="card-box">
                <h2>🧪 Manual Risk Inspector</h2>
                <p style="color: #94A3B8; margin-bottom: 20px;">
                    Perform deep-dive testing by submitting precise custom transaction features directly into the XGBoost production model pipeline.
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Launch Manual Inspector", use_container_width=True, type="secondary"):
            st.session_state.page = "manual"
            st.rerun()

# ==========================================
# PAGE 2: LIVE SIMULATION MODE
# ==========================================
elif st.session_state.page == "simulation":
    if st.button("⬅️ Back to Main Menu"):
        st.session_state.page = "home"
        st.rerun()
        
    st.subheader("📈 Real-Time Transaction Streaming & Risk Telemetry")
    
    # Sidebar controls
    st.sidebar.header("Stream Controls")
    auto_sim = st.sidebar.checkbox("▶️ Enable Continuous Stream", value=True)
    
    if st.sidebar.button("🗑️ Reset Telemetry Buffer"):
        try:
            requests.delete(f"{API_URL}/history/reset")
            st.success("Buffer wiped successfully!")
            st.rerun()
        except:
            st.error("Failed to reset history.")

    # Background automated data injection
    categories_list = ["retail", "electronics", "travel", "food", "entertainment", "services"]
    if auto_sim:
        is_high_risk = random.random() < 0.25
        fake_payload = {
            "TransactionID": f"TXN-SIM-{random.randint(1000, 9999)}",
            "Amount": round(random.uniform(2500.0, 9500.0), 2) if is_high_risk else round(random.uniform(10.0, 400.0), 2),
            "Hour": random.randint(0, 23),
            "CustomerAge": random.randint(18, 70),
            "DistanceToHome": round(random.uniform(300.0, 2000.0), 2) if is_high_risk else round(random.uniform(0.0, 25.0), 2),
            "IsForeignTransaction": 1 if is_high_risk else 0,
            "Category": random.choice(categories_list)
        }
        try:
            requests.post(f"{API_URL}/predict", json=fake_payload, timeout=1)
        except:
            pass

    # Fetch data from API
    try:
        response = requests.get(f"{API_URL}/history", timeout=5)
        data = response.json().get("history", []) if response.status_code == 200 else []
        df = pd.DataFrame(data) if data else pd.DataFrame()
    except:
        df = pd.DataFrame()

    if not df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Tracked Transactions", len(df))
        c2.metric("Fraud Alerts Triggered", len(df[df['Status'] == 'Fraudulent']))
        c3.metric("Average Portfolio Risk", f"{df['Fraud Probability'].mean():.2%}")

        st.markdown("---")
        
        # --- EXPLANATORY INTERACTIVE SCATTER PLOT ---
        st.markdown("### 📊 Interactive Risk Distribution Analysis")
        st.write("This scatter plot maps transaction amounts against their fraud probability score. Each bubble size represents the relative transaction value, helping auditors easily spot anomalous high-value patterns.")
        
        df_sorted = df.sort_values(by="Timestamp")
        
        # Correction ici : passage explicite d'une liste propre pour hover_data
        fig = px.scatter(
            df_sorted,
            x="Timestamp",
            y="Fraud Probability",
            color="Status",
            size="Amount",
            hover_data=["TransactionID", "Category", "Amount"],
            color_discrete_map={"Fraudulent": "#F43F5E", "Legitimate": "#10B981"},
            template="plotly_dark"
        )
        
        fig.update_traces(marker=dict(line=dict(width=1, color='White')))
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Timeline (HH:MM:SS)",
            yaxis_title="Model Fraud Probability Score",
            legend_title="Risk Status",
            hovermode="closest",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("📜 Live Telemetry Audit Log")
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Awaiting incoming simulation telemetry... Data streams will appear shortly.")

    if auto_sim:
        time.sleep(2)
        st.rerun()

# ==========================================
# PAGE 3: MANUAL INSPECTION MODE
# ==========================================
elif st.session_state.page == "manual":
    if st.button("⬅️ Back to Main Menu"):
        st.session_state.page = "home"
        st.rerun()
        
    st.subheader("🧪 Manual Expert Fraud Inspector")
    st.write("Configure custom feature inputs below to evaluate target risk behavior using the underlying machine learning model.")

    with st.form("manual_inspection_form"):
        col_a, col_b = st.columns(2)
        
        with col_a:
            txn_id = st.text_input("Transaction Identifier", f"TXN-AUDIT-{random.randint(100,999)}")
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=100000.0, value=2500.0)
            hour = st.slider("Hour of Occurrence", 0, 23, 22)
            age = st.slider("Cardholder Age", 18, 95, 29)
            
        with col_b:
            distance = st.number_input("Distance to Home Location (km)", min_value=0.0, max_value=20000.0, value=350.0)
            is_foreign = st.selectbox("Foreign Transaction Flag", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            category = st.selectbox("Merchant Category", ["retail", "electronics", "travel", "food", "entertainment", "services"])
            
        submitted = st.form_submit_button("⚡ Execute Model Inference", type="primary")

        if submitted:
            payload = {
                "TransactionID": txn_id,
                "Amount": amount,
                "Hour": hour,
                "CustomerAge": age,
                "DistanceToHome": distance,
                "IsForeignTransaction": is_foreign,
                "Category": category
            }
            
            try:
                res = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
                if res.status_code == 200:
                    result = res.json()
                    status_res = result["status"]
                    prob_res = result["fraud_probability"]
                    
                    st.markdown("---")
                    st.subheader("🔍 Inference Audit Results")
                    
                    col_res1, col_res2 = st.columns(2)
                    with col_res1:
                        if status_res == "Fraudulent":
                            st.error("🚨 HIGH RISK ALERT: Classified as FRAUDULENT")
                        else:
                            st.success("✅ LOW RISK: Classified as LEGITIMATE")
                    with col_res2:
                        st.metric("Model Confidence Score", f"{prob_res:.2%}")
                else:
                    st.error("Inference execution failed via API.")
            except Exception as e:
                st.error(f"Network error connecting to API backend: {e}")