import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# --- CONFIGURATION ---
st.set_page_config(
    page_title="🛡️ AEGIS: Adaptive Deception Grid",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- LOAD THE TRAINED AI MODEL ---
MODEL_FILE = 'cowrie_defense_brain.pkl'
model = None

try:
    if os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        st.toast(f"✅ AI Brain Loaded: {MODEL_FILE}", icon="🧠")
    else:
        st.error(f"❌ Model file '{MODEL_FILE}' not found. Please place it in the same folder.")
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- CUSTOM STYLING ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    h1 { color: #00ff41; font-family: 'Courier New', monospace; text-shadow: 0 0 10px #00ff41; }
    h3 { color: #e0e0e0; font-family: 'Courier New', monospace; }
    .stMetric { background-color: #1f2937; border: 1px solid #333; padding: 10px; border-radius: 5px; }
    div[data-testid="stMarkdownContainer"] p { font-family: 'Courier New', monospace; color: #b0b0b0; }
    </style>
    """, unsafe_allow_html=True)

# --- LIVE TRAFFIC SIMULATOR ---
def get_live_prediction():
    # 1. Generate random input stats
    traffic_scenario = np.random.choice(['scan', 'bruteforce', 'human'], p=[0.6, 0.3, 0.1])
    
    if traffic_scenario == 'scan':
        failed = 0
        success = 0
        commands = 0
        duration = np.random.randint(1, 3) 
    elif traffic_scenario == 'bruteforce':
        failed = np.random.randint(5, 50) 
        success = 0
        commands = 0
        duration = np.random.randint(5, 60)
    else: # Human
        failed = np.random.randint(1, 4)
        success = 1 
        commands = np.random.randint(3, 20) 
        duration = np.random.randint(60, 600)

    # 2. CREATE DATAFRAME FOR MODEL
    input_data = pd.DataFrame([[failed, success, commands, duration]], 
                              columns=['failed_logins', 'success_logins', 'commands_count', 'duration'])
    
    # 3. GET PREDICTION
    if model:
        prediction = model.predict(input_data)[0]
    else:
        prediction = "Model_Missing"

    # 4. DECIDE RISK SCORE
    risk_score = 0.0 # Float ensured
    action = "None"
    
    if prediction == 'BruteForce':
        risk_score = 85.0
        action = "🛑 LATENCY INJECTED"
    elif prediction == 'Attacker_Interaction':
        risk_score = 98.0
        action = "🎣 BAIT FILE DEPLOYED"
    else: # Scanner
        risk_score = 15.0
        action = "None"

    return {
        "timestamp": pd.Timestamp.now(),
        "ip": f"192.168.1.{np.random.randint(10, 255)}",
        "threat_type": prediction,
        "failed_logins": float(failed),
        "duration": float(duration),
        "commands": float(commands),
        "risk_score": float(risk_score),
        "ai_action": action
    }

# --- INITIALIZE HISTORY ---
if 'history' not in st.session_state:
    st.session_state['history'] = pd.DataFrame(columns=['timestamp', 'threat_type', 'duration', 'failed_logins', 'risk_score', 'ai_action'])

# --- DASHBOARD LAYOUT ---
st.title("🛡️ AEGIS: ACTIVE DEFENSE SYSTEM")
st.markdown("**SYSTEM STATUS:** `ARMED & ONLINE` | **MODEL:** `RANDOM FOREST v1.0`")

col1, col2, col3, col4 = st.columns(4)
row2_col1, row2_col2 = st.columns([1, 2])
st.subheader("📜 Live Decision Stream")
placeholder_log = st.empty()

# --- MAIN LOOP ---
for i in range(200):
    
    new_data = get_live_prediction()
    new_row = pd.DataFrame([new_data])
    
    # Append new data
    st.session_state['history'] = pd.concat([st.session_state['history'], new_row], ignore_index=True).tail(50)
    df = st.session_state['history']

    # --- CRITICAL FIX 1: FORCE NUMERIC TYPES ---
    df['risk_score'] = pd.to_numeric(df['risk_score'], errors='coerce').fillna(0)
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce').fillna(0)
    df['failed_logins'] = pd.to_numeric(df['failed_logins'], errors='coerce').fillna(0)
    
    # Update Metrics
    with col1: st.metric("Analyzed Sessions", len(df))
    with col2: st.metric("Brute Force Blocked", len(df[df['threat_type']=='BruteForce']))
    with col3: st.metric("Human Traps Active", len(df[df['threat_type']=='Attacker_Interaction']))
    
    current_risk = float(new_data['risk_score'])
    risk_color = "normal"
    if current_risk > 80: risk_color = "inverse"
    with col4: st.metric("Current Threat Level", f"{current_risk}%", delta_color=risk_color)

    # --- CRITICAL FIX 2: ADD UNIQUE KEYS (key=f"name_{i}") ---
    with row2_col1:
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = current_risk,
            title = {'text': "THREAT SEVERITY", 'font': {'size': 20, 'color': '#00ff41'}},
            gauge = {
                'axis': {'range': [None, 100]}, 
                'bar': {'color': "red" if current_risk > 80 else "#00ff41"},
                'steps': [{'range': [0, 50], 'color': "#333"}, {'range': [50, 100], 'color': "#222"}],
                'threshold': {'line': {'color': "white", 'width': 4}, 'thickness': 0.75, 'value': 90}
            }
        ))
        fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=300)
        # ADDED UNIQUE KEY HERE
        st.plotly_chart(fig_gauge, use_container_width=True, key=f"gauge_{i}")

    with row2_col2:
        color_map = {"Scanner": "#808080", "BruteForce": "#FF4B4B", "Attacker_Interaction": "#FFA500", "Model_Missing": "white"}
        
        if not df.empty:
            fig_scatter = px.scatter(
                df, x="duration", y="failed_logins", color="threat_type",
                size="risk_score", 
                title="AI BEHAVIORAL CLUSTERING (Live)",
                color_discrete_map=color_map,
                template="plotly_dark",
                labels={"duration": "Session Duration (s)", "failed_logins": "Failed Logins (Count)"}
            )
            fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=300)
            # ADDED UNIQUE KEY HERE
            st.plotly_chart(fig_scatter, use_container_width=True, key=f"scatter_{i}")

    # LOG TABLE
    with placeholder_log.container():
        display_cols = ['timestamp', 'ip', 'threat_type', 'failed_logins', 'ai_action']
        st.dataframe(
            df[display_cols].sort_values(by='timestamp', ascending=False).head(5), 
            use_container_width=True, 
            hide_index=True
        )

    time.sleep(1.5)