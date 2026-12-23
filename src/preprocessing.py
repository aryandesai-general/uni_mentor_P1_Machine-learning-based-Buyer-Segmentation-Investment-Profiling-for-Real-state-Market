"""
preprocessing.py
Data preprocessing, feature engineering, and transformation pipeline
for Real Estate Buyer Segmentation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Numerical features for buyer clustering
NUMERICAL_FEATURES = [
    'age',
    'annual_income',
    'credit_score',
    'net_worth_liquid',
    'debt_to_income_ratio',
    'household_size',
    'target_budget',
    'min_bedrooms',
    'min_bathrooms',
    'desired_sqft',
    'investment_horizon_years',
    'expected_roi_pct',
    'down_payment_pct',
    'urgency_months',
    'inquiries_made',
    'portal_views',
    'price_elasticity_score'
]

# Categorical features for buyer profiling
CATEGORICAL_FEATURES = [
    'employment_status',
    'preferred_property_type',
    'preferred_location_type',
    'purchase_purpose',
    'risk_tolerance',
    'financing_type'
]

def engineer_features(df):
    """
    Creates financial ratios and derived investment indicators.
    """
    df = df.copy()
    
    # Financial leverage & affordability metrics
    df['affordability_ratio'] = df['target_budget'] / (df['annual_income'] + 1e-5)
    df['liquid_to_budget_ratio'] = df['net_worth_liquid'] / (df['target_budget'] + 1e-5)
    df['estimated_downpayment_amount'] = (df['target_budget'] * df['down_payment_pct']) / 100.0
    df['liquid_cushion_after_downpayment'] = df['net_worth_liquid'] - df['estimated_downpayment_amount']
    
    # Intent intensity score (activity vs urgency)
    df['market_engagement_intensity'] = (df['inquiries_made'] * 2.0 + df['portal_views']) / (df['urgency_months'] + 0.5)
    
    # Target ROI to Horizon ratio (Return Velocity)
    df['roi_velocity'] = df['expected_roi_pct'] / (df['investment_horizon_years'] + 1e-5)
    
    return df

def get_preprocessor(scaler_type='robust'):
    """
    Builds a scikit-learn ColumnTransformer for preprocessing.
    """
    scaler = RobustScaler() if scaler_type == 'robust' else StandardScaler()
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', scaler, NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_clustering_data(df, use_engineered=True, scaler_type='robust'):
    """
    Prepares scaled feature matrix for unsupervised clustering.
    """
    df_feat = engineer_features(df) if use_engineered else df.copy()
    
    feature_cols = NUMERICAL_FEATURES.copy()
    if use_engineered:
        feature_cols.extend([
            'affordability_ratio',
            'liquid_to_budget_ratio',
            'market_engagement_intensity',
            'roi_velocity'
        ])
        
    scaler = RobustScaler() if scaler_type == 'robust' else StandardScaler()
    scaled_num = scaler.fit_transform(df_feat[feature_cols])
    scaled_df = pd.DataFrame(scaled_num, columns=feature_cols, index=df.index)
    
    return scaled_df, scaler, feature_cols
