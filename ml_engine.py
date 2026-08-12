"""
===============================================================================
ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE - ML ENGINE MODULE
===============================================================================
Academic & Enterprise Overview:
Machine Learning Model: Isolation Forest (iForest)
Reference: Liu, Ting, Zhou (2008) "Isolation Forest", IEEE ICDM.

Why Isolation Forest for Synthetic Fraud Detection?
1. Unsupervised Nature: Synthetic identity fraud lacks historic ground truth labels 
   during creation because accounts appear legitimate until bust-out.
2. Low Linear Complexity: O(n log n) efficiency for enterprise scale graphs.
3. Subspace Tree Partitioning: Isolates anomalous clusters (dense shared asset subgraphs)
   much closer to tree roots compared to sparse, isolated normal nodes.

Risk Score Normalization Formula:
Raw decision score s_i from IsolationForest is transformed to [0, 100]:
    Risk_Score_i = Clip( 100 * ( (Max_Score - s_i) / (Max_Score - Min_Score) ), 0, 100 )
Anomalous accounts (lowest s_i) yield Risk Scores approaching 100.
===============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from typing import Tuple, Dict, Any

def train_isolation_forest_model(
    df_features: pd.DataFrame,
    contamination: float = 0.15,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Trains an Isolation Forest model on engineered graph topological features
    and calculates a normalized ML Risk Score (0-100) for every account.
    
    Args:
        df_features (pd.DataFrame): DataFrame produced by `graph_engine.extract_graph_features`.
        contamination (float): Expected proportion of synthetic fraud anomalies in the dataset.
        seed (int): Random state seed.
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]:
            - DataFrame with added columns ['raw_anomaly_score', 'ml_risk_score', 'risk_category']
            - Model performance & statistical evaluation summary.
    """
    feature_cols = [
        'cluster_size',
        'cluster_customer_count',
        'cluster_device_count',
        'cluster_account_count',
        'shared_device_count',
        'shared_account_count',
        'customer_degree',
        'cluster_density'
    ]

    X = df_features[feature_cols].copy()

    # Initialize Isolation Forest
    clf = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=seed,
        bootstrap=True,
        n_jobs=1
    )

    # Fit model & predict
    clf.fit(X)
    
    # Raw decision function: lower scores indicate higher anomaly severity
    raw_scores = clf.decision_function(X)
    predictions = clf.predict(X)  # -1 for anomaly, 1 for inlier

    df_out = df_features.copy()
    df_out['raw_anomaly_score'] = raw_scores
    df_out['is_anomaly_predicted'] = (predictions == -1)

    # Normalize raw decision function to 0-100 Risk Score
    min_s = raw_scores.min()
    max_s = raw_scores.max()
    
    if max_s - min_s > 1e-6:
        # Invert so lower decision score -> higher risk score
        norm_score = (max_s - raw_scores) / (max_s - min_s) * 100.0
    else:
        norm_score = np.zeros_like(raw_scores)

    # Apply hybrid heuristic adjustment: accounts with direct shared devices/bank accounts
    # automatically receive a minimum risk floor boost of 75.0
    has_shared_infrastructure = (df_out['shared_device_count'] > 0) | (df_out['shared_account_count'] > 0)
    adjusted_risk_score = np.where(
        has_shared_infrastructure,
        np.maximum(norm_score, 80.0),
        norm_score
    )

    df_out['ml_risk_score'] = np.round(adjusted_risk_score, 1)

    # Assign Enterprise Risk Category
    def classify_risk(score: float) -> str:
        if score >= 75.0:
            return 'HIGH (BUST-OUT RISK)'
        elif score >= 45.0:
            return 'MEDIUM (ELEVATED)'
        else:
            return 'LOW (NORMAL)'

    df_out['risk_category'] = df_out['ml_risk_score'].apply(classify_risk)

    metrics = {
        "model_type": "Isolation Forest (scikit-learn)",
        "total_evaluated": len(df_out),
        "anomalies_detected": int((df_out['ml_risk_score'] >= 75.0).sum()),
        "avg_high_risk_score": float(df_out[df_out['ml_risk_score'] >= 75.0]['ml_risk_score'].mean() if (df_out['ml_risk_score'] >= 75.0).any() else 0.0),
        "contamination_param": contamination
    }

    return df_out, metrics

if __name__ == "__main__":
    from data_generator import generate_synthetic_identity_dataset
    from graph_engine import build_fraud_network_graph, extract_graph_features

    df_raw, _ = generate_synthetic_identity_dataset(80, 2, 10)
    G = build_fraud_network_graph(df_raw)
    feats = extract_graph_features(G, df_raw)
    scored_df, stats = train_isolation_forest_model(feats)

    print("ML Engine Test Passed!")
    print("Evaluation Stats:", stats)
    print(scored_df[['customer_id', 'component_id', 'cluster_customer_count', 'ml_risk_score', 'risk_category']].head(15))
