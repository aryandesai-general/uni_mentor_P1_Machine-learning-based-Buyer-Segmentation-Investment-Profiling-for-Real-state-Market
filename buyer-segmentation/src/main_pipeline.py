"""Rebuild the buyer analysis from the two raw CSV files."""
from pathlib import Path

if __package__:
    from .step1_data_cleaning import clean_listings_data, clean_clients_data
    from .step2_feature_encoding import perform_step2_feature_encoding
    from .step3_to_6_clustering import run_clustering_pipeline
else:
    from step1_data_cleaning import clean_listings_data, clean_clients_data
    from step2_feature_encoding import perform_step2_feature_encoding
    from step3_to_6_clustering import run_clustering_pipeline


def run_full_project():
    data = Path(__file__).resolve().parents[1] / 'data'
    clean_listings_data(data / 'raw_listings.csv', data / 'cleaned_listings.csv')
    clean_clients_data(data / 'raw_clients.csv', data / 'cleaned_clients.csv')
    perform_step2_feature_encoding(data)
    return run_clustering_pipeline(data)


if __name__ == '__main__':
    run_full_project()
