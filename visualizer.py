"""
===============================================================================
ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE - VISUALIZER MODULE
===============================================================================
Academic & Enterprise Overview:
Visualization Paradigm: 3D Force-Directed Graph Rendering (Plotly Scatter3d)
Security Operations Center (SOC) Aesthetic Standards:
  - Deep Black Canvas (#000000) for maximum high-contrast visual clarity.
  - Node Color Matrix:
      * Normal User Nodes  -> Pure White (#FFFFFF)
      * Fraud Ring Nodes   -> Electric Crimson Red (#FF2B2B)
      * Shared Assets (Devices/Bank Accounts) -> Metallic Silver/Grey (#888888)
      * Individual Phones  -> Muted Dark Slate (#444444)
  - 3D Interactive Controls: Rotation, Pan, Zoom, and Entity Hover Inspection.
===============================================================================
"""

import plotly.graph_objects as go
import networkx as nx
import pandas as pd
from typing import Dict, Tuple, Any

def render_3d_network_graph(
    G: nx.Graph,
    pos_3d: Dict[str, Tuple[float, float, float]],
    df_scored: pd.DataFrame
) -> go.Figure:
    """
    Renders an interactive Plotly 3D scatter plot of the network topology.
    
    Args:
        G (nx.Graph): NetworkX Graph object.
        pos_3d (Dict): Node -> (x, y, z) 3D coordinate dictionary.
        df_scored (pd.DataFrame): DataFrame containing account risk scores and metadata.
        
    Returns:
        go.Figure: Fully styled Plotly 3D Figure object.
    """
    # Create lookup map for fast customer risk score retrieval
    risk_map = {}
    component_map = {}
    for _, row in df_scored.iterrows():
        cid = row['customer_id']
        risk_map[cid] = row['ml_risk_score']
        component_map[cid] = row['component_id']

    # -------------------------------------------------------------------------
    # 1. Build Edge Lines Trace
    # -------------------------------------------------------------------------
    edge_x, edge_y, edge_z = [], [], []

    for edge in G.edges():
        x0, y0, z0 = pos_3d[edge[0]]
        x1, y1, z1 = pos_3d[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='rgba(120, 140, 160, 0.25)', width=1.5),
        hoverinfo='none',
        name='Network Edge'
    )

    # -------------------------------------------------------------------------
    # 2. Categorize Nodes for Color-Coded Rendering
    # -------------------------------------------------------------------------
    node_groups = {
        "Normal Users": {"x": [], "y": [], "z": [], "hover": [], "color": "#FFFFFF", "size": 6, "symbol": "circle"},
        "Fraud Ring Users": {"x": [], "y": [], "z": [], "hover": [], "color": "#FF2B2B", "size": 10, "symbol": "diamond"},
        "Shared Asset (Device/Bank)": {"x": [], "y": [], "z": [], "hover": [], "color": "#888888", "size": 8, "symbol": "square"},
        "Individual Attributes": {"x": [], "y": [], "z": [], "hover": [], "color": "#444444", "size": 4, "symbol": "circle"}
    }

    for node in G.nodes():
        x, y, z = pos_3d[node]
        node_attr = G.nodes[node]
        ntype = node_attr.get('node_type', 'Attribute')
        is_fraud = node_attr.get('is_fraud', False)

        degree = G.degree(node)

        if ntype == 'Customer':
            name = node_attr.get('name', 'N/A')
            risk = risk_map.get(node, 0.0)
            comp_id = component_map.get(node, "N/A")
            
            hover_text = (
                f"<b>ACCOUNT:</b> {node}<br>"
                f"<b>NAME:</b> {name}<br>"
                f"<b>TYPE:</b> Customer<br>"
                f"<b>CLUSTER ID:</b> {comp_id}<br>"
                f"<b>ML RISK SCORE:</b> <span style='color: {'red' if risk>=75 else 'white'};'>{risk}/100</span><br>"
                f"<b>DEGREE:</b> {degree}"
            )

            if is_fraud or risk >= 75.0:
                cat = "Fraud Ring Users"
            else:
                cat = "Normal Users"
        else:
            # Asset node
            hover_text = (
                f"<b>ASSET ID:</b> {node}<br>"
                f"<b>TYPE:</b> {ntype}<br>"
                f"<b>CONNECTED CUSTOMERS:</b> {degree}"
            )

            if degree > 1 and ntype in ['Device', 'BankAccount']:
                cat = "Shared Asset (Device/Bank)"
                hover_text += "<br><b style='color:#FF2B2B;'>⚠️ HIGH RISK SHARED ASSET</b>"
            else:
                cat = "Individual Attributes"

        node_groups[cat]["x"].append(x)
        node_groups[cat]["y"].append(y)
        node_groups[cat]["z"].append(z)
        node_groups[cat]["hover"].append(hover_text)

    # -------------------------------------------------------------------------
    # 3. Assemble Plotly Traces
    # -------------------------------------------------------------------------
    data_traces = [edge_trace]

    for cat_name, group in node_groups.items():
        if group["x"]:
            trace = go.Scatter3d(
                x=group["x"], y=group["y"], z=group["z"],
                mode='markers',
                marker=dict(
                    size=group["size"],
                    color=group["color"],
                    symbol=group["symbol"],
                    line=dict(color='#000000', width=0.5),
                    opacity=0.9
                ),
                text=group["hover"],
                hoverinfo='text',
                name=cat_name
            )
            data_traces.append(trace)

    # -------------------------------------------------------------------------
    # 4. Apply Deep Black SOC Layout Theme (#000000)
    # -------------------------------------------------------------------------
    fig = go.Figure(data=data_traces)

    fig.update_layout(
        paper_bgcolor='#000000',
        plot_bgcolor='#000000',
        margin=dict(l=0, r=0, b=0, t=30),
        legend=dict(
            font=dict(color='#FFFFFF', size=11),
            bgcolor='rgba(10, 15, 25, 0.8)',
            bordercolor='rgba(255, 255, 255, 0.2)',
            borderwidth=1,
            x=0.01,
            y=0.99
        ),
        scene=dict(
            xaxis=dict(
                backgroundcolor='#000000',
                gridcolor='#1A1A1A',
                showbackground=True,
                zerolinecolor='#222222',
                showticklabels=False,
                title=''
            ),
            yaxis=dict(
                backgroundcolor='#000000',
                gridcolor='#1A1A1A',
                showbackground=True,
                zerolinecolor='#222222',
                showticklabels=False,
                title=''
            ),
            zaxis=dict(
                backgroundcolor='#000000',
                gridcolor='#1A1A1A',
                showbackground=True,
                zerolinecolor='#222222',
                showticklabels=False,
                title=''
            ),
            camera=dict(
                eye=dict(x=1.3, y=1.3, z=1.1)
            )
        )
    )

    return fig

def inject_soc_css():
    """
    Injects custom CSS to style Streamlit into a high-end Security Operations Center (SOC) theme.
    """
    import streamlit as st
    st.markdown("""
        <style>
        /* Import Enterprise Monospace & Sans-serif fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

        /* Global Background & Font Settings */
        .stApp {
            background-color: #05070B !important;
            font-family: 'Inter', sans-serif;
            color: #E2E8F0;
        }

        /* Top Header Styling */
        .soc-header {
            background: linear-gradient(135deg, #0A0F1D 0%, #030508 100%);
            border: 1px solid #1E293B;
            border-left: 4px solid #00F0FF;
            padding: 18px 24px;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px rgba(0, 240, 255, 0.05);
        }
        
        .soc-title {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 24px;
            color: #FFFFFF;
            letter-spacing: 1px;
            margin: 0;
        }

        .soc-subtitle {
            font-size: 13px;
            color: #94A3B8;
            margin-top: 4px;
            margin-bottom: 0;
        }

        /* Metric Cards */
        .soc-metric-card {
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 16px;
            text-align: center;
            backdrop-filter: blur(10px);
            transition: all 0.2s ease-in-out;
        }

        .soc-metric-card:hover {
            border-color: #334155;
            transform: translateY(-2px);
        }

        .soc-metric-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 26px;
            font-weight: 700;
            margin-top: 4px;
        }

        .soc-metric-label {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #64748B;
        }

        /* Streamlit Dataframe Customization */
        .stDataFrame {
            border: 1px solid #1E293B !important;
            border-radius: 8px !important;
            overflow: hidden;
        }

        /* Primary Action Button - Threat Quarantine */
        div.stButton > button:first-child {
            background: linear-gradient(135deg, #DC2626 0%, #991B1B 100%) !important;
            color: #FFFFFF !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-weight: 700 !important;
            border: 1px solid #EF4444 !important;
            border-radius: 6px !important;
            padding: 12px 20px !important;
            width: 100% !important;
            box-shadow: 0 4px 14px rgba(220, 38, 38, 0.4) !important;
            transition: all 0.2s ease !important;
        }

        div.stButton > button:first-child:hover {
            background: linear-gradient(135deg, #EF4444 0%, #B91C1C 100%) !important;
            box-shadow: 0 6px 20px rgba(239, 68, 68, 0.6) !important;
            transform: scale(1.01);
        }

        /* Custom Alert Containers */
        .soc-alert-success {
            background: rgba(16, 185, 129, 0.1);
            border: 1px solid #10B981;
            color: #34D399;
            padding: 12px;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
        }
        </style>
    """, unsafe_allow_html=True)
