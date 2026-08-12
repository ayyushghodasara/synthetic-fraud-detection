"""
===============================================================================
ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE (BUST-OUT DETECTION)
===============================================================================
Main Streamlit Application Entry Point
Tech Stack: Python, Streamlit, NetworkX, Plotly, Scikit-Learn, Pandas, Faker

Academic & Security Architecture Overview:
This application provides real-time threat intelligence for Security Operations
Center (SOC) analysts to detect and mitigate Synthetic Identity Fraud (Bust-Out Fraud).

Core Pipeline Execution Flow:
1. Data Generation (data_generator.py): Synthesizes customer profiles + fraud ring injection.
2. Network Topology (graph_engine.py): Builds NetworkX bipartite graph & extracts 3D positions.
3. Machine Learning Scoring (ml_engine.py): Trains Isolation Forest model & normalizes risk scores (0-100).
4. 3D Visualizer (visualizer.py): Renders interactive Plotly 3D network topology graph.
5. Threat Mitigation (app.py): Investigation Hub allowing active quarantine of compromised clusters.
===============================================================================
"""

import datetime
import pandas as pd
import streamlit as st

# Import Engine Modules
from data_generator import generate_synthetic_identity_dataset
from graph_engine import build_fraud_network_graph, extract_graph_features, compute_3d_positions
from ml_engine import train_isolation_forest_model
from visualizer import render_3d_network_graph, inject_soc_css

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & SOC THEME SETUP
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Synthetic Identity Fraud Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Enterprise Security Operations Center (SOC) Dark Theme CSS
inject_soc_css()

# Initialize Session State for Threat Quarantine Tracking & Audit Logs
if 'quarantined_clusters' not in st.session_state:
    st.session_state['quarantined_clusters'] = set()

if 'audit_logs' not in st.session_state:
    st.session_state['audit_logs'] = []

# -----------------------------------------------------------------------------
# SIDEBAR CONTROL PANEL
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<h2 style='color:#00F0FF; font-family:monospace; margin-bottom:0;'>🛡️ SOC CONTROLS</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748B; font-size:12px;'>Synthetic Identity Detection Engine v2.4</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 📊 Dataset Parameters")
    total_customers = st.slider("Total Customer Accounts", min_value=50, max_value=300, value=150, step=25)
    num_fraud_rings = st.slider("Fraud Rings Injected", min_value=1, max_value=5, value=2, step=1)
    ring_size = st.slider("Accounts Per Fraud Ring", min_value=4, max_value=20, value=12, step=2)
    random_seed = st.number_input("Random Seed (Reproducibility)", min_value=1, max_value=999, value=42, step=1)

    st.markdown("---")
    st.markdown("### 🤖 ML Model Parameters")
    contamination = st.slider("Isolation Forest Contamination", min_value=0.05, max_value=0.30, value=0.15, step=0.01)
    risk_threshold = st.slider("High-Risk Alert Threshold (0-100)", min_value=50, max_value=90, value=75, step=5)

    st.markdown("---")
    btn_rescan = st.button("⚡ REGENERATE & RESCAN NETWORK")

# -----------------------------------------------------------------------------
# DATA ENGINE PIPELINE EXECUTION (CACHED FOR PERFORMANCE)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_fraud_detection_pipeline(customers_cnt, num_rings, r_size, seed, contamination_param):
    """
    Executes end-to-end backend pipeline:
      1. Dynamic synthetic data creation
      2. Graph topology construction
      3. Graph feature extraction
      4. Isolation Forest model training & normalized risk scoring
      5. 3D force-directed coordinate computation
    """
    # 1. Data Generation
    df_raw, meta = generate_synthetic_identity_dataset(
        total_customers=customers_cnt,
        num_fraud_rings=num_rings,
        ring_size=r_size,
        seed=seed
    )

    # 2. Build Graph Topology
    G = build_fraud_network_graph(df_raw)

    # 3. Extract Graph Topological Features
    df_features = extract_graph_features(G, df_raw)

    # 4. Train Isolation Forest & Calculate Normalized ML Risk Scores (0-100)
    df_scored, ml_metrics = train_isolation_forest_model(
        df_features,
        contamination=contamination_param,
        seed=seed
    )

    # Merge raw identity information back into scored dataframe
    df_final = pd.merge(
        df_raw[['customer_id', 'name', 'phone', 'device_hash', 'bank_account', 'is_fraud', 'ring_id']],
        df_scored,
        on='customer_id'
    )

    # 5. Compute 3D Coordinates
    pos_3d = compute_3d_positions(G, seed=seed)

    return df_final, G, pos_3d, meta, ml_metrics

with st.spinner("🔄 Running Network Topology & Isolation Forest Anomaly Analysis..."):
    df_final, G, pos_3d, meta, ml_metrics = run_fraud_detection_pipeline(
        total_customers, num_fraud_rings, ring_size, random_seed, contamination
    )

# -----------------------------------------------------------------------------
# TOP HEADER BANNER
# -----------------------------------------------------------------------------
st.markdown(f"""
    <div class="soc-header">
        <div class="soc-title">ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE</div>
        <div class="soc-subtitle">Real-Time Bust-Out Attack Detection • Graph Analytics & Unsupervised Machine Learning (Isolation Forest)</div>
    </div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# TOP KPI METRICS CARDS
# -----------------------------------------------------------------------------
total_nodes = G.number_of_nodes()
total_edges = G.number_of_edges()
high_risk_accounts = (df_final['ml_risk_score'] >= risk_threshold).sum()

# Count distinct high risk clusters
flagged_clusters = df_final[df_final['ml_risk_score'] >= risk_threshold]['component_id'].nunique()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.markdown(f"""
        <div class="soc-metric-card">
            <div class="soc-metric-label">Total Accounts Scanned</div>
            <div class="soc-metric-value" style="color: #00F0FF;">{len(df_final):,}</div>
        </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown(f"""
        <div class="soc-metric-card">
            <div class="soc-metric-label">Network Topology</div>
            <div class="soc-metric-value" style="color: #E2E8F0;">{total_nodes} <span style="font-size:14px; color:#64748B;">Nodes</span> / {total_edges} <span style="font-size:14px; color:#64748B;">Edges</span></div>
        </div>
    """, unsafe_allow_html=True)

with kpi3:
    st.markdown(f"""
        <div class="soc-metric-card">
            <div class="soc-metric-label">High-Risk Fraud Rings</div>
            <div class="soc-metric-value" style="color: #FF2B2B;">{flagged_clusters} <span style="font-size:14px; color:#FF8888;">Detected</span></div>
        </div>
    """, unsafe_allow_html=True)

with kpi4:
    st.markdown(f"""
        <div class="soc-metric-card">
            <div class="soc-metric-label">Accounts At Bust-Out Risk</div>
            <div class="soc-metric-value" style="color: #FFB800;">{high_risk_accounts} <span style="font-size:14px; color:#64748B;">Identified</span></div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MAIN LAYOUT: LEFT COLUMN (3D GRAPH) | RIGHT COLUMN (INVESTIGATION HUB)
# -----------------------------------------------------------------------------
col_left, col_right = st.columns([1.35, 1.0])

# =============================================================================
# LEFT COLUMN: 3D NETWORK GRAPH VISUALIZER
# =============================================================================
with col_left:
    st.markdown("### 🌐 3D Network Topology Visualizer")
    st.markdown(
        "<p style='font-size:12px; color:#94A3B8; margin-top:-10px;'>"
        "Interactive 3D graph canvas (<code style='color:#00F0FF;'>go.Scatter3d</code>). "
        "Rotate, zoom, and hover over nodes to inspect shared infrastructure."
        "</p>",
        unsafe_allow_html=True
    )

    # Render Plotly 3D Graph
    fig_3d = render_3d_network_graph(G, pos_3d, df_final)
    st.plotly_chart(fig_3d, use_container_width=True, height=650)

    # Legend & Key Explanations
    st.markdown("""
        <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid #1E293B; padding: 12px; border-radius: 6px; font-size: 11px; color: #CBD5E1;">
            <b>Visual Taxonomy Legend:</b><br>
            ⚪ <b style="color:#FFFFFF;">White Circles</b>: Legitimate Accounts (Sparse Isolated Graph Structure)<br>
            ♦️ <b style="color:#FF2B2B;">Red Diamonds</b>: Synthetic Identity Fraud Accounts (High Density Cluster Members)<br>
            ▪️ <b style="color:#888888;">Grey Squares</b>: Shared Infrastructure (Device Hashes / Mule Bank Accounts)
        </div>
    """, unsafe_allow_html=True)

# =============================================================================
# RIGHT COLUMN: INVESTIGATION HUB & THREAT MITIGATION
# =============================================================================
with col_right:
    st.markdown("### 🔎 SOC Threat Investigation Hub")
    st.markdown(
        "<p style='font-size:12px; color:#94A3B8; margin-top:-10px;'>"
        "Select a flagged cluster to inspect shared attributes, verify ML anomaly scores, and execute quarantine actions."
        "</p>",
        unsafe_allow_html=True
    )

    # Extract Clusters sorted by anomaly count and cluster size
    cluster_summary = df_final.groupby('component_id').agg(
        total_accounts=('customer_id', 'count'),
        max_risk=('ml_risk_score', 'max'),
        avg_risk=('ml_risk_score', 'mean'),
        shared_devices=('shared_device_count', 'max'),
        shared_accounts=('shared_account_count', 'max')
    ).reset_index().sort_values(by=['max_risk', 'total_accounts'], ascending=False)

    # Dropdown selector for flagged clusters
    cluster_list = cluster_summary['component_id'].tolist()
    
    # Format cluster labels for dropdown
    def format_cluster_option(cid):
        row = cluster_summary[cluster_summary['component_id'] == cid].iloc[0]
        status = "🚨 HIGH RISK" if row['max_risk'] >= risk_threshold else "🟢 NORMAL"
        quarantined = " [FROZEN]" if cid in st.session_state['quarantined_clusters'] else ""
        return f"{cid} ({row['total_accounts']} Accounts | Max Risk: {row['max_risk']:.1f}/100) {status}{quarantined}"

    selected_cluster_id = st.selectbox(
        "Select Target Cluster / Fraud Ring for Inspection:",
        options=cluster_list,
        format_func=format_cluster_option
    )

    if selected_cluster_id:
        # Get details for selected cluster
        cluster_accounts = df_final[df_final['component_id'] == selected_cluster_id].sort_values(
            by='ml_risk_score', ascending=False
        )

        c_info = cluster_summary[cluster_summary['component_id'] == selected_cluster_id].iloc[0]

        is_quarantined = selected_cluster_id in st.session_state['quarantined_clusters']

        # Cluster Status Container
        status_color = "#FF2B2B" if c_info['max_risk'] >= risk_threshold else "#10B981"
        status_text = "SYNTHETIC FRAUD RING DETECTED" if c_info['max_risk'] >= risk_threshold else "STANDARD CUSTOMER SUBGRAPH"

        st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.9); border: 1px solid {status_color}; border-left: 4px solid {status_color}; padding: 12px; border-radius: 6px; margin-bottom: 15px;">
                <div style="font-size: 11px; text-transform: uppercase; color: #94A3B8;">Cluster Status</div>
                <div style="font-size: 16px; font-weight: 700; color: {status_color};">{status_text}</div>
                <div style="font-size: 12px; color: #E2E8F0; margin-top: 4px;">
                    • Total Connected Accounts: <b>{c_info['total_accounts']}</b><br>
                    • Shared Device Fingerprints: <b>{c_info['shared_devices']}</b><br>
                    • Shared Bank Mule Accounts: <b>{c_info['shared_accounts']}</b><br>
                    • Max Cluster ML Risk Score: <b style="color: {status_color};">{c_info['max_risk']:.1f} / 100</b>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Compromised Accounts Data Table
        st.markdown("#### 📄 Accounts Belonging to Selected Cluster")

        display_df = cluster_accounts[[
            'customer_id', 'name', 'phone', 'device_hash', 'bank_account', 'ml_risk_score', 'risk_category'
        ]].copy()

        display_df.columns = [
            'Customer ID', 'Name', 'Phone (Burner)', 'Shared Device Hash', 'Shared Bank Account', 'ML Risk Score', 'Risk Category'
        ]

        # Highlight ML Risk Score in red for high risk accounts using Pandas Styler
        def highlight_high_risk(val):
            if isinstance(val, (int, float)) and val >= risk_threshold:
                return 'background-color: rgba(239, 68, 68, 0.25); color: #FF2B2B; font-weight: bold;'
            elif isinstance(val, (int, float)) and val >= 45.0:
                return 'background-color: rgba(245, 158, 11, 0.2); color: #F59E0B;'
            return 'color: #FFFFFF;'

        styled_table = display_df.style.map(highlight_high_risk, subset=['ML Risk Score'])

        st.dataframe(
            styled_table,
            use_container_width=True,
            height=240,
            hide_index=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # PRIMARY ACTION BUTTON: FREEZE ACCOUNTS & QUARANTINE ASSETS
        # ---------------------------------------------------------------------
        if is_quarantined:
            st.markdown("""
                <div class="soc-alert-success">
                    ✅ ACCOUNTS FROZEN & ASSETS QUARANTINED<br>
                    All credit lines blocked. Digital fingerprints added to Enterprise Threat Blacklist.
                </div>
            """, unsafe_allow_html=True)
        else:
            btn_freeze = st.button("🚨 FREEZE ACCOUNTS & QUARANTINE ASSETS", key=f"freeze_{selected_cluster_id}")
            if btn_freeze:
                # Update Session State
                st.session_state['quarantined_clusters'].add(selected_cluster_id)
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                log_entry = (
                    f"[{timestamp}] ACTION: QUARANTINE | Cluster: {selected_cluster_id} | "
                    f"Accounts Frozen: {c_info['total_accounts']} | Triggered By: SOC Analyst"
                )
                st.session_state['audit_logs'].append(log_entry)
                st.rerun()

    # -------------------------------------------------------------------------
    # REAL-TIME AUDIT LOG
    # -------------------------------------------------------------------------
    if st.session_state['audit_logs']:
        st.markdown("---")
        st.markdown("#### 📜 SOC Incident Audit Trail")
        for log in reversed(st.session_state['audit_logs'][-5:]):
            st.markdown(f"<div style='font-family:monospace; font-size:11px; color:#34D399; margin-bottom:4px;'>{log}</div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# FOOTER & ACADEMIC DOCUMENTATION SUMMARY
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
    <div style="text-align: center; font-size: 12px; color: #64748B;">
        Enterprise Synthetic Identity Fraud Engine • Built with NetworkX 3.0, Plotly 5.18, Scikit-Learn Isolation Forest & Streamlit
    </div>
""", unsafe_allow_html=True)
