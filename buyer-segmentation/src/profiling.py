"""
profiling.py
Cluster persona synthesis, investment profiling, and centroid analysis.
"""

import numpy as np
import pandas as pd

def build_cluster_profiles(df, cluster_col='cluster'):
    """
    Computes mean and median summaries across clusters for demographic,
    financial, and behavioral dimensions.
    """
    key_metrics = [
        'age', 'annual_income', 'credit_score', 'net_worth_liquid',
        'debt_to_income_ratio', 'target_budget', 'min_bedrooms',
        'desired_sqft', 'investment_horizon_years', 'expected_roi_pct',
        'down_payment_pct', 'inquiries_made', 'price_elasticity_score'
    ]
    
    profiles = df.groupby(cluster_col)[key_metrics].agg(['mean', 'median'])
    return profiles

def map_archetype_personas(df, cluster_col='cluster'):
    """
    Infers actionable investment personas based on cluster centroid signatures:
    - Target budget
    - Expected ROI
    - Investment horizon
    - Net worth
    - Purchase purpose distribution
    """
    grouped = df.groupby(cluster_col)
    persona_mapping = {}
    
    for cluster_id, group in grouped:
        avg_budget = group['target_budget'].mean()
        avg_roi = group['expected_roi_pct'].mean()
        avg_horizon = group['investment_horizon_years'].mean()
        avg_income = group['annual_income'].mean()
        top_purpose = group['purchase_purpose'].mode()[0]
        
        if avg_budget > 1800000 or avg_income > 350000:
            persona_name = "Ultra High-Net-Worth (UHNW) Luxury Preserver"
            risk_profile = "Conservative Capital Preserver"
            strategy = "Prime Trophy Assets, Luxury Waterfront/Resorts, Estate Preservation"
        elif avg_roi >= 12.0 and avg_horizon <= 5:
            persona_name = "Speculative High-Yield Growth Flipper"
            risk_profile = "Aggressive Speculator"
            strategy = "Distressed Acquisitions, Rapid Rehabs, Emerging Tech Corridors"
        elif "Rental" in top_purpose or avg_roi > 7.5:
            persona_name = "Cash-Flow Rental Portfolio Builder"
            risk_profile = "Yield-Driven Balanced"
            strategy = "Multi-Family Units, High Cap-Rate Urban/Suburban Rentals"
        elif avg_income > 150000 and avg_budget > 600000:
            persona_name = "Affluent Executive Family Upsizer"
            risk_profile = "Moderate Stability-Oriented"
            strategy = "Premium Suburban Single-Family, School District Anchors"
        else:
            persona_name = "First-Time Entry Homebuyer"
            risk_profile = "Prudent Value-Seeker"
            strategy = "Affordable Condos, Starter Townhomes, FHA/Conforming Loans"
            
        persona_mapping[cluster_id] = {
            'persona_name': persona_name,
            'risk_profile': risk_profile,
            'investment_strategy': strategy,
            'cluster_size': len(group),
            'avg_budget': round(avg_budget, 2),
            'avg_income': round(avg_income, 2),
            'avg_expected_roi': round(avg_roi, 2),
            'avg_horizon_yrs': round(avg_horizon, 1)
        }
        
    return persona_mapping

def calculate_normalized_radar_data(df, cluster_col='cluster', radar_features=None):
    """
    Computes min-max normalized feature means (0 to 1) for radar chart visualization.
    """
    if radar_features is None:
        radar_features = [
            'annual_income',
            'net_worth_liquid',
            'target_budget',
            'desired_sqft',
            'expected_roi_pct',
            'investment_horizon_years',
            'price_elasticity_score'
        ]
        
    # Min-max scaling across entire dataset
    norm_df = df[radar_features].copy()
    for col in radar_features:
        min_v = norm_df[col].min()
        max_v = norm_df[col].max()
        norm_df[col] = (norm_df[col] - min_v) / (max_v - min_v + 1e-6)
        
    norm_df[cluster_col] = df[cluster_col]
    radar_means = norm_df.groupby(cluster_col).mean()
    return radar_means
