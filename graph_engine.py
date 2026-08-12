"""
===============================================================================
ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE - GRAPH ENGINE MODULE
===============================================================================
Academic & Enterprise Overview:
Graph Analytics models financial networks as a bipartite or multi-partite graph 
G = (V, E) where:
  - Vertex set V includes Customer Entities (C) and Digital Infrastructure (D, B, P)
  - Edge set E represents ownership/association relationships.

Key Graph Algorithmic Concepts:
1. Connected Components: Subgraphs where any two vertices are connected to each 
   other by paths. In normal retail banking, each customer forms an isolated star 
   graph of size ~4 (Customer -> 1 Device, 1 Account, 1 Phone).
   Synthetic identity fraud rings form dense connected components containing multiple 
   Customer nodes linked to identical Device/Account vertices.
2. Degree Centrality & Asset Sharing: Shared asset nodes (Device/Bank Account) 
   exhibit high degree centrality relative to isolated attributes.
===============================================================================
"""

import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any

def build_fraud_network_graph(df: pd.DataFrame) -> nx.Graph:
    """
    Constructs an undirected NetworkX Graph from the customer dataset.
    
    Nodes are assigned attributes:
      - 'node_type': ['Customer', 'Device', 'BankAccount', 'Phone']
      - 'is_fraud': Boolean flag (for evaluation/visualization)
      - 'label': Human readable display label
      
    Edges connect Customer IDs to their associated attributes.
    """
    G = nx.Graph()

    for idx, row in df.iterrows():
        cust_id = row['customer_id']
        device = row['device_hash']
        bank_acc = row['bank_account']
        phone = row['phone']
        is_fraud = row['is_fraud']
        name = row['name']

        # Add Customer Node
        G.add_node(
            cust_id,
            node_type='Customer',
            name=name,
            is_fraud=is_fraud,
            label=f"{name} ({cust_id})"
        )

        # Add Shared / Individual Asset Nodes
        G.add_node(device, node_type='Device', label=device)
        G.add_node(bank_acc, node_type='BankAccount', label=bank_acc)
        G.add_node(phone, node_type='Phone', label=phone)

        # Add Edges (Customer <-> Attributes)
        G.add_edge(cust_id, device, relationship='USES_DEVICE')
        G.add_edge(cust_id, bank_acc, relationship='FUNDED_BY')
        G.add_edge(cust_id, phone, relationship='HAS_PHONE')

    return G

def extract_graph_features(G: nx.Graph, df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates graph topology metrics for each customer account to feed into 
    the Machine Learning Isolation Forest model.
    
    Extracted Features:
      - cluster_size: Total nodes in the connected component
      - cluster_customer_count: Number of customer nodes in component
      - cluster_device_count: Number of device nodes in component
      - cluster_account_count: Number of bank account nodes in component
      - customer_degree: Direct degree of the customer node
      - shared_device_count: Number of devices connected to >1 customer
      - shared_account_count: Number of bank accounts connected to >1 customer
      - cluster_density: Network density of the sub-graph
    """
    features = []

    # Map connected components
    components = list(nx.connected_components(G))
    node_to_component_id = {}
    comp_metrics = {}

    for comp_id, comp in enumerate(components):
        subG = G.subgraph(comp)
        cust_nodes = [n for n in comp if G.nodes[n].get('node_type') == 'Customer']
        dev_nodes = [n for n in comp if G.nodes[n].get('node_type') == 'Device']
        acc_nodes = [n for n in comp if G.nodes[n].get('node_type') == 'BankAccount']
        
        # Calculate shared devices & accounts (nodes connected to >1 customer)
        shared_devices = sum(1 for d in dev_nodes if G.degree(d) > 1)
        shared_accounts = sum(1 for a in acc_nodes if G.degree(a) > 1)
        
        density = nx.density(subG) if len(comp) > 1 else 0.0

        comp_metrics[comp_id] = {
            'cluster_size': len(comp),
            'cluster_customer_count': len(cust_nodes),
            'cluster_device_count': len(dev_nodes),
            'cluster_account_count': len(acc_nodes),
            'shared_devices': shared_devices,
            'shared_accounts': shared_accounts,
            'cluster_density': density
        }

        for node in comp:
            node_to_component_id[node] = comp_id

    # Compute features specifically for Customer rows in DataFrame
    for _, row in df.iterrows():
        cust_id = row['customer_id']
        comp_id = node_to_component_id[cust_id]
        m = comp_metrics[comp_id]

        features.append({
            'customer_id': cust_id,
            'component_id': f"CLUSTER-{comp_id:03d}",
            'cluster_size': m['cluster_size'],
            'cluster_customer_count': m['cluster_customer_count'],
            'cluster_device_count': m['cluster_device_count'],
            'cluster_account_count': m['cluster_account_count'],
            'shared_device_count': m['shared_devices'],
            'shared_account_count': m['shared_accounts'],
            'customer_degree': G.degree(cust_id),
            'cluster_density': m['cluster_density']
        })

    return pd.DataFrame(features)

def compute_3d_positions(G: nx.Graph, seed: int = 42) -> Dict[str, Tuple[float, float, float]]:
    """
    Computes 3D coordinates (x, y, z) for all graph nodes using NetworkX's
    3D Spring Layout algorithm (Fruchterman-Reingold force-directed solver).
    
    Args:
        G (nx.Graph): NetworkX Graph.
        seed (int): Random seed for layout reproducibility.
        
    Returns:
        Dict[str, Tuple[float, float, float]]: Node -> (x, y, z) coordinate mapping.
    """
    pos_3d = nx.spring_layout(G, dim=3, k=0.35, iterations=50, seed=seed)
    return {node: (coords[0], coords[1], coords[2]) for node, coords in pos_3d.items()}

if __name__ == "__main__":
    from data_generator import generate_synthetic_identity_dataset
    df_test, _ = generate_synthetic_identity_dataset(50, 1, 8)
    G_test = build_fraud_network_graph(df_test)
    feats = extract_graph_features(G_test, df_test)
    pos = compute_3d_positions(G_test)
    print("Graph Engine Test Passed!")
    print(f"Nodes: {G_test.number_of_nodes()}, Edges: {G_test.number_of_edges()}")
    print(feats.head())
