"""Train origin clustering model using K-Means."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from typing import Tuple, Dict, Any


def find_optimal_clusters(X: np.ndarray, max_k: int = 10) -> Tuple[int, np.ndarray]:
    """
    Find optimal number of clusters using elbow method and silhouette score.
    
    Args:
        X: Feature matrix
        max_k: Maximum number of clusters to test
        
    Returns:
        Tuple of (optimal_k, inertias)
    """
    inertias = []
    silhouette_scores = []
    davies_bouldin_scores = []
    
    print("Testing cluster numbers...")
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        
        inertias.append(kmeans.inertia_)
        silhouette = silhouette_score(X, kmeans.labels_)
        davies_bouldin = davies_bouldin_score(X, kmeans.labels_)
        
        silhouette_scores.append(silhouette)
        davies_bouldin_scores.append(davies_bouldin)
        
        print(f"  k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette:.4f}, DB Index={davies_bouldin:.4f}")
    
    # Find optimal k by silhouette score (higher is better)
    optimal_k = np.argmax(silhouette_scores) + 2
    
    print(f"\n✓ Optimal clusters (by Silhouette): k={optimal_k}")
    
    return optimal_k, inertias


def train_origin_clustering(
    X_origin: np.ndarray,
    origin_names: list,
    n_components: int = 3,
    max_clusters: int = 10,
) -> Tuple[KMeans, Dict[str, Any]]:
    """
    Train K-Means clustering model for origin grouping.
    
    Args:
        X_origin: Origin-aggregated features (n_origins, n_features)
        origin_names: List of origin country names
        n_components: Number of PCA components
        max_clusters: Maximum clusters to test in elbow method
        
    Returns:
        Tuple of (trained_model, training_results)
    """
    print("\n" + "=" * 80)
    print("TRAINING ORIGIN CLUSTERING MODEL")
    print("=" * 80)
    
    print(f"\nDataset:")
    print(f"  Origins: {len(X_origin)}")
    print(f"  Features: {X_origin.shape[1]}")
    print(f"  Origins: {', '.join(origin_names[:5])}{'...' if len(origin_names) > 5 else ''}")
    
    # =========================================================================
    # 1. Standardize Features
    # =========================================================================
    print("\n[1/3] Standardizing features...")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_origin)
    print(f"✓ Scaled to mean=0, std=1")
    
    # =========================================================================
    # 2. Dimensionality Reduction (PCA)
    # =========================================================================
    print(f"\n[2/3] Dimensionality reduction (PCA to {n_components} components)...")
    
    pca = PCA(n_components=min(n_components, X_scaled.shape[1]))
    X_pca = pca.fit_transform(X_scaled)
    
    explained_variance = pca.explained_variance_ratio_
    cumsum_variance = np.cumsum(explained_variance)
    
    print(f"✓ Explained variance ratio: {explained_variance}")
    print(f"✓ Cumulative explained variance: {cumsum_variance[-1]:.4f}")
    
    # =========================================================================
    # 3. Elbow Method & Silhouette Analysis
    # =========================================================================
    print(f"\n[3/3] Finding optimal number of clusters...")
    
    optimal_k, inertias = find_optimal_clusters(X_pca, max_k=max_clusters)
    
    # =========================================================================
    # Final Model Training
    # =========================================================================
    print(f"\nTraining final K-Means model with k={optimal_k}...")
    
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_pca)
    
    silhouette = silhouette_score(X_pca, clusters)
    davies_bouldin = davies_bouldin_score(X_pca, clusters)
    
    print(f"\n✓ Training complete")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    
    # =========================================================================
    # Cluster Analysis
    # =========================================================================
    print(f"\nCluster Assignment:")
    for cluster_id in range(optimal_k):
        mask = clusters == cluster_id
        origins_in_cluster = [origin_names[i] for i in range(len(origin_names)) if mask[i]]
        print(f"  Cluster {cluster_id}: {len(origins_in_cluster)} origins")
        print(f"    {', '.join(origins_in_cluster)}")
    
    # Compile results
    training_results = {
        'model_type': 'K-Means Clustering',
        'task': 'Origin Grouping',
        'n_clusters': optimal_k,
        'pca_components': pca.n_components,
        'explained_variance': explained_variance,
        'silhouette_score': float(silhouette),
        'davies_bouldin_score': float(davies_bouldin),
        'inertias': inertias,
        'cluster_assignments': clusters,
        'pca_model': pca,
        'scaler': scaler,
    }
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE ✓")
    print("=" * 80 + "\n")
    
    return kmeans, training_results
