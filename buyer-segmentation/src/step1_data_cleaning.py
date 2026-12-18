# Step 1: Data Cleaning Module
# Author: Aryan Desai | Unified Mentor Internship
import pandas as pd
import numpy as np
import os

def clean_listings_data(input_path, output_path):
    print("=" * 70)
    print("1. CLEANING LISTINGS DATASET (raw_listings.csv)")
    print("=" * 70)
    
    df = pd.read_csv(input_path)
    initial_shape = df.shape
    print(f"Initial shape: {initial_shape[0]} rows, {initial_shape[1]} columns")
    
    # 1.1 Strip whitespace from all string columns
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].str.strip()
    
    # 1.2 Check and remove duplicate listings
    dup_count = df.duplicated(subset=['listing_id']).sum()
    print(f"Duplicate listing_id count: {dup_count}")
    if dup_count > 0:
        raise ValueError('Duplicate listing_id in input')
        
    # 1.3 Clean and convert sale_price to numeric (strip '$' and ',')
    df['sale_price_cleaned'] = (
        df['sale_price']
        .astype(str)
        .str.replace('$', '', regex=False)
        .str.replace(',', '', regex=False)
        .astype(float)
    )
    print(f"Cleaned sale_price: Min=${df['sale_price_cleaned'].min():,.2f}, Max=${df['sale_price_cleaned'].max():,.2f}")
    
    # 1.4 Standardize transaction_date to YYYY-MM-DD
    df['transaction_date_parsed'] = pd.to_datetime(df['transaction_date'], format='%d-%m-%Y', errors='raise')
    df['transaction_date_std'] = df['transaction_date_parsed'].dt.strftime('%Y-%m-%d')
    print(f"Date range: {df['transaction_date_std'].min()} to {df['transaction_date_std'].max()}")
    
    # 1.5 Handle missing client_ref for 'Available' units
    # In real estate listings, Available units do not have buyers yet.
    df['client_ref'] = df['client_ref'].replace({'nan': np.nan, 'None': np.nan, '': np.nan})
    sold_missing_client = df[(df['listing_status'] == 'Sold') & (df['client_ref'].isna())]
    print(f"Sold units with missing buyer reference: {len(sold_missing_client)}")
    print(f"Available inventory units awaiting buyer: {df['client_ref'].isna().sum()}")
    
    # 1.6 Normalize categorical labels
    df['unit_category'] = df['unit_category'].str.capitalize()
    df['listing_status'] = df['listing_status'].str.capitalize()
    
    # Organize columns cleanly
    cleaned_df = pd.DataFrame({
        'listing_id': df['listing_id'],
        'tower_number': df['tower_number'],
        'transaction_date': df['transaction_date_std'],
        'unit_category': df['unit_category'],
        'unit_number': df['unit_number'],
        'floor_area_sqft': df['floor_area_sqft'].round(2),
        'sale_price': df['sale_price_cleaned'].round(2),
        'listing_status': df['listing_status'],
        'client_ref': df['client_ref']
    })
    
    cleaned_df.to_csv(output_path, index=False)
    print(f"Successfully saved cleaned listings to: {output_path}")
    print(f"Final shape: {cleaned_df.shape}\n")
    return cleaned_df


def clean_clients_data(input_path, output_path):
    print("=" * 70)
    print("2. CLEANING CLIENTS DATASET (raw_clients.csv)")
    print("=" * 70)
    
    df = pd.read_csv(input_path)
    initial_shape = df.shape
    print(f"Initial shape: {initial_shape[0]} rows, {initial_shape[1]} columns")
    
    # 2.1 Strip whitespace from all string columns
    for col in df.select_dtypes(include=['object', 'string']).columns:
        df[col] = df[col].str.strip()
        
    # 2.2 Check and remove duplicate client records
    dup_clients = df.duplicated(subset=['client_id']).sum()
    print(f"Duplicate client_id count: {dup_clients}")
    if dup_clients > 0:
        raise ValueError('Duplicate client_id in input')
        
    # 2.3 Check and handle missing attributes
    missing_summary = df.isnull().sum()
    print("Missing values summary:")
    print(missing_summary[missing_summary > 0] if missing_summary.sum() > 0 else "  No missing values detected.")
    
    # 2.4 Parse mixed date_of_birth and calculate chronological Age
    # Date formats in the dataset include DD-MM-YYYY, MM/DD/YYYY, and M/D/YYYY
    dates = df['date_of_birth']
    # Slash dates include unambiguous US dates. Hyphen dates follow the
    # day-first convention documented for this source.
    slash = dates.str.contains('/', na=False)
    df['dob_parsed'] = pd.to_datetime(dates.where(slash), format='%m/%d/%Y').fillna(
        pd.to_datetime(dates.where(~slash), format='%d-%m-%Y')
    )
    reference_year = 2026  # Current operating year
    df['age'] = reference_year - df['dob_parsed'].dt.year
    df['date_of_birth_std'] = df['dob_parsed'].dt.strftime('%Y-%m-%d')
    print(f"Derived Age statistics: Min={df['age'].min()} yrs, Median={df['age'].median():.0f} yrs, Max={df['age'].max()} yrs")
    
    # 2.5 Normalize categorical labels strictly matching PRD definitions:
    # client_type: 'Company' -> 'Corporate', 'Individual' -> 'Individual'
    df['client_type_norm'] = df['client_type'].replace({'Company': 'Corporate', 'Individual': 'Individual'})
    
    # acquisition_purpose: 'Home' -> 'Personal use', 'Investment' -> 'Investment'
    df['acquisition_purpose_norm'] = df['acquisition_purpose'].replace({'Home': 'Personal use', 'Investment': 'Investment'})
    
    # gender: 'M' -> 'Male', 'F' -> 'Female'
    df['gender_norm'] = df['gender'].replace({'M': 'Male', 'F': 'Female'})
    
    # loan_applied: Ensure 'Yes'/'No' standardization
    df['loan_applied_norm'] = df['loan_applied'].str.capitalize()
    
    # referral_channel: Ensure proper casing
    df['referral_channel_norm'] = df['referral_channel'].str.capitalize()
    
    # Validate satisfaction score range (1 to 5)
    valid_scores = df['satisfaction_score'].between(1, 5).all()
    if not valid_scores:
        raise ValueError('Expected satisfaction scores from 1 to 5')
    
    # Organize final clean dataframe
    cleaned_df = pd.DataFrame({
        'client_id': df['client_id'],
        'client_type': df['client_type_norm'],
        'first_name': df['first_name'],
        'last_name': df['last_name'],
        'date_of_birth': df['date_of_birth_std'],
        'age': df['age'].astype(int),
        'gender': df['gender_norm'],
        'country': df['country'],
        'region': df['region'],
        'acquisition_purpose': df['acquisition_purpose_norm'],
        'satisfaction_score': df['satisfaction_score'].astype(int),
        'loan_applied': df['loan_applied_norm'],
        'referral_channel': df['referral_channel_norm']
    })
    
    cleaned_df.to_csv(output_path, index=False)
    print(f"Successfully saved cleaned clients to: {output_path}")
    print(f"Final shape: {cleaned_df.shape}\n")
    return cleaned_df


if __name__ == '__main__':
    from pathlib import Path
    data = Path(__file__).resolve().parents[1] / 'data'
    clean_listings_data(data / 'raw_listings.csv', data / 'cleaned_listings.csv')
    clean_clients_data(data / 'raw_clients.csv', data / 'cleaned_clients.csv')
