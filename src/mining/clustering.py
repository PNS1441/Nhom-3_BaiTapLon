from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pandas as pd

def cluster_regimes(df, n_clusters=3):
    """Phân cụm Regime (thời kỳ thị trường) dựa trên Volatility, Return, Momentum"""
    # Lấy các đặc trưng số để phân cụm
    features = ['return', 'volatility_7d', 'momentum_7d', 'volume_change']
    X = df[features].copy()
    
    # Xử lý NaN (phòng ngừa)
    X = X.fillna(0)
    
    # Chuẩn hóa
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Phân cụm KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Tính Silhouette (đánh giá chất lượng)
    try:
        sil_score = silhouette_score(X_scaled, clusters)
    except:
        sil_score = None
        
    # Gán nhãn cụm vào dataframe
    df_clustered = df.copy()
    df_clustered['cluster'] = clusters
    
    # Profiling: Trung bình mỗi cụm
    cluster_profiles = df_clustered.groupby('cluster')[features].mean()
    
    return df_clustered, cluster_profiles, sil_score
