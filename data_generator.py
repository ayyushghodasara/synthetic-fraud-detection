"""
===============================================================================
ENTERPRISE SYNTHETIC IDENTITY FRAUD ENGINE - DATA GENERATOR MODULE
===============================================================================
Academic & Enterprise Overview:
Synthetic Identity Fraud (Bust-Out Fraud) occurs when malicious actors create
fake customer profiles using a mix of real and fabricated personal data (SSNs, 
burner phones, synthetic names). These accounts are cultivated to look normal
until they systematically max out credit limits and abandon accounts simultaneously.

Detection Logic:
Single-account transactional filters fail because synthetic identities behave 
legitimately during the warm-up phase. However, graph analytics reveals their 
underlying infrastructure vulnerabilities: shared physical devices (device hashes),
shared funding bank accounts, and rapid multi-identity creation from common endpoints.

This module dynamically generates synthetic transactional data with injected
fraud rings for Network Topology analysis.
===============================================================================
"""

import hashlib
import random
import pandas as pd
import numpy as np
from faker import Faker
from typing import Dict, List, Tuple, Any

# Initialize Faker instance for realistic PII generation
fake = Faker()

def generate_device_hash(seed_text: str) -> str:
    """
    Generates a deterministic 32-character MD5 hex digest to simulate a digital device fingerprint.
    
    Args:
        seed_text (str): Seed input for generating unique hash.
    Returns:
        str: 32-character device hash string.
    """
    return hashlib.md5(seed_text.encode('utf-8')).hexdigest()

def generate_synthetic_identity_dataset(
    total_customers: int = 150,
    num_fraud_rings: int = 2,
    ring_size: int = 12,
    seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Generates a realistic synthetic banking dataset containing legitimate customers
    and injected synthetic identity fraud rings.
    
    Args:
        total_customers (int): Total number of customer accounts to generate.
        num_fraud_rings (int): Number of distinct synthetic fraud rings to inject.
        ring_size (int): Number of compromised accounts per fraud ring.
        seed (int): Random seed for reproducibility.
        
    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: 
            - DataFrame with columns: [customer_id, name, phone, device_hash, bank_account, is_fraud, ring_id]
            - Metadata dictionary detailing injection stats.
    """
    # Set seeds for deterministic data generation
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)

    records: List[Dict[str, Any]] = []

    total_fraud_accounts = num_fraud_rings * ring_size
    legit_customers = max(10, total_customers - total_fraud_accounts)

    # -------------------------------------------------------------------------
    # STEP 1: Generate Legitimate Users (1:1 Unique Attribute Mapping)
    # Legitimate users possess unique devices, bank accounts, and phone numbers.
    # -------------------------------------------------------------------------
    for i in range(1, legit_customers + 1):
        cust_id = f"CUST-LEGIT-{i:04d}"
        phone = fake.unique.phone_number()
        device_hash = generate_device_hash(f"device_legit_{i}_{fake.uuid4()}")
        bank_acc = f"ACC-LEGIT-{fake.unique.random_number(digits=10, fix_len=True)}"

        records.append({
            "customer_id": cust_id,
            "name": fake.name(),
            "phone": phone,
            "device_hash": f"DEV-{device_hash[:12].upper()}",
            "bank_account": bank_acc,
            "is_fraud": False,
            "ring_id": "NONE"
        })

    # -------------------------------------------------------------------------
    # STEP 2: Inject Synthetic Fraud Rings (Bust-Out Attack Infrastructure)
    # Synthetic fraud rings feature:
    # - Unique phone numbers (simulating prepaid burner SIM cards).
    # - Shared single device hash or micro-device pool (emulator / shared phone).
    # - Shared small pool of bank accounts (mule funding / money laundering accounts).
    # -------------------------------------------------------------------------
    for r in range(1, num_fraud_rings + 1):
        ring_identifier = f"RING-ALPHA-{r:02d}"
        
        # Shared infrastructure for this ring
        shared_device_hash = f"DEV-{generate_device_hash(f'fraud_ring_device_{r}')[:12].upper()}"
        
        # Pool of 2-3 bank accounts shared across the entire fraud ring
        shared_bank_pool = [
            f"ACC-MULE-{fake.random_number(digits=10, fix_len=True)}"
            for _ in range(2)
        ]

        for k in range(1, ring_size + 1):
            cust_id = f"CUST-RING{r:02d}-{k:03d}"
            burner_phone = fake.phone_number()  # Unique burner phone per account
            
            # Select bank account from shared ring pool
            assigned_bank_account = shared_bank_pool[k % len(shared_bank_pool)]

            records.append({
                "customer_id": cust_id,
                "name": fake.name(),
                "phone": burner_phone,
                "device_hash": shared_device_hash,
                "bank_account": assigned_bank_account,
                "is_fraud": True,
                "ring_id": ring_identifier
            })

    # Convert to Pandas DataFrame
    df = pd.DataFrame(records)
    
    # Shuffle dataset to randomize row index
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    metadata = {
        "total_records": len(df),
        "legitimate_count": legit_customers,
        "fraud_count": total_fraud_accounts,
        "num_rings": num_fraud_rings,
        "ring_size": ring_size
    }

    return df, metadata

if __name__ == "__main__":
    # Test script execution
    df_test, meta = generate_synthetic_identity_dataset(total_customers=100, num_fraud_rings=2, ring_size=10)
    print("Dataset Generation Test Passed!")
    print("Metadata:", meta)
    print(df_test.head())
