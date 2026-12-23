"""Fit and compare models on the same standardized buyer features."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def fit_segments(matrix, k, algorithm):
    model = (KMeans(n_clusters=k, random_state=42, n_init=25)
             if algorithm == 'K-Means' else AgglomerativeClustering(n_clusters=k, linkage='ward'))
    with threadpool_limits(limits=1):
        labels = model.fit_predict(matrix)
    return model, labels


def run_clustering_pipeline(data_dir):
    data = Path(data_dir)
    features = pd.read_csv(data / 'encoded_buyer_features.csv').set_index('client_id')
    if not features.index.is_unique or not np.isfinite(features).all().all():
        raise ValueError('Expected a unique client ID and finite values for every buyer')
    matrix = pd.DataFrame(StandardScaler().fit_transform(features), index=features.index,
                          columns=features.columns)
    matrix.to_csv(data / 'scaled_features.csv')
    profiles = features.copy()
    metrics = []
    for k in range(2, 9):
        for algorithm in ['K-Means', 'Ward']:
            model, labels = fit_segments(matrix, k, algorithm)
            metrics.append(dict(k=k, algorithm=algorithm, silhouette=silhouette_score(matrix, labels),
                                davies_bouldin=davies_bouldin_score(matrix, labels),
                                inertia=getattr(model, 'inertia_', None)))
            if k == 4:
                column = 'kmeans_cluster' if algorithm == 'K-Means' else 'hierarchical_cluster'
                profiles[column] = labels
    pd.DataFrame(metrics).to_csv(data / 'model_comparison.csv', index=False)
    pca = PCA(n_components=2, svd_solver='full')
    profiles[['pca1', 'pca2']] = pca.fit_transform(matrix)
    profiles['buyer_segment'] = 'Group ' + (profiles.kmeans_cluster + 1).astype(str)
    profiles.to_csv(data / 'clustered_buyer_profiles.csv')
    behavior = matrix.drop(columns=matrix.filter(regex='^(country_|region_|is_international$)').columns)
    _, alternate = fit_segments(behavior, 4, 'K-Means')
    print(f'Geography sensitivity (adjusted Rand index): {adjusted_rand_score(profiles.kmeans_cluster, alternate):.4f}')
    print('Variance in two PCA axes:', pca.explained_variance_ratio_)
    return profiles


if __name__ == '__main__':
    run_clustering_pipeline(Path(__file__).resolve().parents[1] / 'data')
