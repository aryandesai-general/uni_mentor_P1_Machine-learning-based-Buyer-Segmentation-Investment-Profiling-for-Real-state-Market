# Step 2: Feature Encoding Module
# Author: Aryan Desai | Unified Mentor Internship
import pandas as pd
import numpy as np
import os


def perform_step2_feature_encoding(data_dir):
    print("=" * 70)
    print("STEP 2: FEATURE ENCODING PIPELINE")
    print("=" * 70)
    
    clients_path = os.path.join(data_dir, 'cleaned_clients.csv')
    listings_path = os.path.join(data_dir, 'cleaned_listings.csv')
    
    clients_df = pd.read_csv(clients_path)
    listings_df = pd.read_csv(listings_path)
    
    print(f"Loaded Cleaned Clients: {clients_df.shape}")
    print(f"Loaded Cleaned Listings: {listings_df.shape}")
    
    # 1. Aggregate transaction-level metrics for each client
    sold_units = listings_df[listings_df['listing_status'] == 'Sold'].copy()
    if not sold_units['client_ref'].isin(clients_df['client_id']).all():
        raise ValueError('A sold listing has a missing or unknown client reference')
    client_tx = sold_units.groupby('client_ref').agg(
        total_investment=('sale_price', 'sum'),
        avg_price_per_unit=('sale_price', 'mean'),
        units_purchased=('listing_id', 'count'),
        total_sqft=('floor_area_sqft', 'sum'),
        avg_sqft=('floor_area_sqft', 'mean'),
        office_ratio=('unit_category', lambda x: (x == 'Office').mean())
    ).reset_index()
    
    # 2. Merge client demographics with transaction footprint
    master_df = pd.merge(clients_df, client_tx, left_on='client_id', right_on='client_ref', how='inner', validate='one_to_one')
    master_df.drop(columns=['client_ref'], inplace=True)
    
    print(f"\nMerged Buyer Profile Matrix: {master_df.shape}")
    
    # -------------------------------------------------------------------------
    # 3. Label / Binary Encoding (PRD Requirement)
    # -------------------------------------------------------------------------
    print("\n--- 3.1 Applying Label Encoding on Binary Categoricals ---")
    
    # client_type: Individual -> 0, Corporate -> 1
    master_df['client_type_encoded'] = (master_df['client_type'] == 'Corporate').astype(int)
    print("client_type: Corporate=1, Individual=0 ->", master_df['client_type_encoded'].value_counts().to_dict())
    
    # acquisition_purpose: Personal use -> 0, Investment -> 1
    master_df['acquisition_purpose_encoded'] = (master_df['acquisition_purpose'] == 'Investment').astype(int)
    print("acquisition_purpose: Investment=1, Personal use=0 ->", master_df['acquisition_purpose_encoded'].value_counts().to_dict())
    
    # loan_applied: No -> 0, Yes -> 1
    master_df['loan_applied_encoded'] = (master_df['loan_applied'] == 'Yes').astype(int)
    print("loan_applied: Yes=1, No=0 ->", master_df['loan_applied_encoded'].value_counts().to_dict())
    
    # gender: Female -> 0, Male -> 1
    master_df['gender_encoded'] = (master_df['gender'] == 'Male').astype(int)
    print("gender: Male=1, Female=0 ->", master_df['gender_encoded'].value_counts().to_dict())
    
    # International Flag (Global Investor indicator)
    master_df['is_international'] = (master_df['country'] != 'USA').astype(int)
    print("is_international: Non-USA=1, USA=0 ->", master_df['is_international'].value_counts().to_dict())
    
    # -------------------------------------------------------------------------
    # 4. One-Hot Encoding (PRD Requirement)
    # -------------------------------------------------------------------------
    print("\n--- 4.1 Applying One-Hot Encoding on Nominal Categoricals ---")
    
    # 4.1 referral_channel
    channel_dummies = pd.get_dummies(master_df['referral_channel'], prefix='channel', drop_first=True, dtype=int)
    print(f"referral_channel dummy columns: {list(channel_dummies.columns)}")
    
    # 4.2 country
    country_dummies = pd.get_dummies(master_df['country'], prefix='country', drop_first=True, dtype=int)
    print(f"country dummy columns ({len(country_dummies.columns)} countries): {list(country_dummies.columns[:5])} ...")
    
    # 4.3 Macro-geographic Region / Top Regions
    # Map regions to macro continental zones to prevent high-dimensional collinearity
    region_macro_map = {
        'California': 'North America - West', 'Nevada': 'North America - West', 'Oregon': 'North America - West',
        'Washington': 'North America - West', 'Arizona': 'North America - West', 'Utah': 'North America - West',
        'Colorado': 'North America - Central', 'Texas': 'North America - Central', 'New York': 'North America - East',
        'Virginia': 'North America - East', 'Florida': 'North America - East', 'Georgia': 'North America - East',
        'Ohio': 'North America - Central', 'British Columbia': 'Canada', 'Alberta': 'Canada', 'Ontario': 'Canada', 'Quebec': 'Canada',
        'England': 'UK & Ireland', 'Scotland': 'UK & Ireland', 'Wales': 'UK & Ireland', 'Northern Ireland': 'UK & Ireland',
        'Berlin': 'Western Europe', 'Bavaria': 'Western Europe', 'Hamburg': 'Western Europe', 'Hesse': 'Western Europe',
        'North Rhine-Westphalia': 'Western Europe', 'Ile-de-France': 'Western Europe', 'Provence': 'Western Europe',
        'Brittany': 'Western Europe', 'Normandy': 'Western Europe', 'Occitanie': 'Western Europe',
        'Brussels': 'Western Europe', 'Flanders': 'Western Europe', 'Wallonia': 'Western Europe',
        'Mexico City': 'Latin America', 'Jalisco': 'Latin America', 'Nuevo Leon': 'Latin America', 'Puebla': 'Latin America', 'Baja California': 'Latin America',
        'New South Wales': 'Asia-Pacific', 'Victoria': 'Asia-Pacific', 'Queensland': 'Asia-Pacific', 'Western Australia': 'Asia-Pacific', 'South Australia': 'Asia-Pacific',
        'Saint Petersburg': 'Eastern Europe', 'Moscow Oblast': 'Eastern Europe', 'Krasnodar Krai': 'Eastern Europe', 'Novosibirsk': 'Eastern Europe', 'Tatarstan': 'Eastern Europe',
        'Capital Region': 'Nordics', 'North Denmark': 'Nordics', 'Southern Denmark': 'Nordics', 'Zealand': 'Nordics'
    }
    master_df['macro_region'] = master_df['region'].map(region_macro_map).fillna('Other')
    region_dummies = pd.get_dummies(master_df['macro_region'], prefix='region', drop_first=True, dtype=int)
    print(f"macro_region dummy columns: {list(region_dummies.columns)}")
    
    # -------------------------------------------------------------------------
    # 5. Assemble Full Encoded Feature Matrix
    # -------------------------------------------------------------------------
    feature_columns_base = [
        'client_id',
        'age',
        'total_investment',
        'avg_price_per_unit',
        'units_purchased',
        'avg_sqft',
        'office_ratio',
        'satisfaction_score',
        'client_type_encoded',
        'acquisition_purpose_encoded',
        'loan_applied_encoded',
        'gender_encoded',
        'is_international'
    ]
    
    encoded_features_df = pd.concat([
        master_df[feature_columns_base],
        channel_dummies,
        country_dummies,
        region_dummies
    ], axis=1)
    
    output_path = os.path.join(data_dir, 'encoded_buyer_features.csv')
    encoded_features_df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 70)
    print(f"STEP 2 SUCCESSFUL: Saved {encoded_features_df.shape[0]} samples with {encoded_features_df.shape[1] - 1} features")
    print(f"File destination: {output_path}")
    print("=" * 70)
    return encoded_features_df

if __name__ == '__main__':
    from pathlib import Path
    perform_step2_feature_encoding(Path(__file__).resolve().parents[1] / 'data')
