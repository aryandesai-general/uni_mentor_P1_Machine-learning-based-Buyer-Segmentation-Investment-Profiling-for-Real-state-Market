"""
segmentation.py
Clustering algorithms and validation metrics for real estate buyer segmentation.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

def evaluate_clustering_range(X, k_range=range(2, 9), random_state=42):
    """
    Computes Elbow (inertia), Silhouette, Calinski-Harabasz, and Davies-Bouldin metrics
    across a range of cluster values (K).
    """
    results = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(X)
        
        sil = silhouette_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        db = davies_bouldin_score(X, labels)
        inertia = kmeans.inertia_
        
        results.append({
            'k': k,
            'inertia': inertia,
            'silhouette_score': sil,
            'calinski_harabasz_score': ch,
            'davies_bouldin_score': db
        })
        
    return pd.DataFrame(results)

def fit_kmeans(X, n_clusters=5, random_state=42):
    """
    Fits K-Means algorithm and returns model and labels.
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', n_init=20, random_state=random_state)
    labels = kmeans.fit_predict(X)
    return kmeans, labels

def fit_gmm(X, n_components=5, random_state=42):
    """
    Fits Gaussian Mixture Model with BIC/AIC calculation.
    """
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=random_state)
    labels = gmm.fit_predict(X)
    bic = gmm.bic(X)
    aic = gmm.aic(X)
    return gmm, labels, bic, aic

def fit_hierarchical(X, n_clusters=5, linkage='ward'):
    """
    Fits Agglomerative Hierarchical Clustering.
    """
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = agg.fit_predict(X)
    return agg, labels

def apply_pca(X, n_components=2, random_state=42):
    """
    Performs Principal Component Analysis for dimensionality reduction and 2D/3D visualization.
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    reduced_coords = pca.fit_transform(X)
    explained_variance = pca.explained_variance_ratio_
    return pca, reduced_coords, explained_variance
