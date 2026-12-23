"""
recommender.py
Intelligent property recommendation engine based on buyer investment profiles and constraints.
"""

import numpy as np
import pandas as pd

def compute_buyer_property_suitability(buyer_series, property_df, top_n=5):
    """
    Ranks properties for an individual buyer based on:
    1. Budget alignment (penalizes exceeding budget or drastically under-budget)
    2. Bedroom & bathroom sufficiency
    3. Property type match
    4. Location preference match
    5. Expected ROI vs property return potential (Cap Rate / Appreciation)
    """
    scores = []
    
    b_budget = buyer_series['target_budget']
    b_type = buyer_series['preferred_property_type']
    b_loc = buyer_series['preferred_location_type']
    b_beds = buyer_series['min_bedrooms']
    b_baths = buyer_series['min_bathrooms']
    b_roi = buyer_series['expected_roi_pct']
    b_purpose = buyer_series['purchase_purpose']
    
    for idx, prop in property_df.iterrows():
        p_price = prop['price']
        
        # 1. Budget Score (0 to 35 points)
        if p_price <= b_budget:
            # Reward efficient utilization
            budget_ratio = p_price / b_budget
            budget_score = 35.0 * (1.0 - abs(0.90 - budget_ratio) * 0.8)
        else:
            # Penalty for exceeding budget
            overrun_ratio = (p_price - b_budget) / b_budget
            budget_score = max(0.0, 35.0 * (1.0 - overrun_ratio * 4.0))
            
        # 2. Space Requirement Score (0 to 20 points)
        bed_diff = prop['bedrooms'] - b_beds
        bath_diff = prop['bathrooms'] - b_baths
        space_score = 20.0
        if bed_diff < 0:
            space_score -= abs(bed_diff) * 10.0
        if bath_diff < 0:
            space_score -= abs(bath_diff) * 5.0
        space_score = max(0.0, space_score)
        
        # 3. Type & Location Match (0 to 25 points)
        type_score = 15.0 if prop['property_type'] == b_type else 5.0
        loc_score = 10.0 if prop['location_type'] == b_loc else 2.0
        
        # 4. Investment Alignment Score (0 to 20 points)
        if 'Rental' in b_purpose:
            # Focus on cap rate
            roi_match = max(0.0, 20.0 - abs(b_roi - prop['estimated_cap_rate_pct']) * 2.0)
        elif 'Appreciation' in b_purpose or 'Flipping' in b_purpose:
            # Focus on projected 5yr appreciation
            roi_match = max(0.0, 20.0 - abs(b_roi - prop['projected_5yr_appreciation_pct']) * 1.5)
        else:
            # Primary residence: balanced appreciation
            roi_match = 16.0
            
        total_score = max(0.0, budget_score + space_score + type_score + loc_score + roi_match)
        
        scores.append({
            'property_id': prop['property_id'],
            'property_type': prop['property_type'],
            'location_type': prop['location_type'],
            'price': prop['price'],
            'bedrooms': prop['bedrooms'],
            'bathrooms': prop['bathrooms'],
            'sqft': prop['sqft'],
            'estimated_cap_rate_pct': prop['estimated_cap_rate_pct'],
            'projected_5yr_appreciation_pct': prop['projected_5yr_appreciation_pct'],
            'match_score': round(total_score, 1)
        })
        
    res_df = pd.DataFrame(scores).sort_values(by='match_score', ascending=False)
    return res_df.head(top_n)
