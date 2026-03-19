from sklearn.ensemble import IsolationForest
import pandas as pd

def detect_anomalies(df, contamination=0.01):
    """Phát hiện các điểm bất thường (Pump & Dump) - Nhánh thay thế cho Bán giám sát (Tiêu chí F)"""
    
    # Sử dụng Return và Volatility để phát hiện bất thường
    features = ['return', 'volatility_7d']
    X = df[features].copy().fillna(0)
    
    # Huấn luyện Isolation Forest
    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    df['is_anomaly'] = iso_forest.fit_predict(X)
    
    # -1 là bất thường, 1 là bình thường. Ta chuyển về 1 là bất thường, 0 là bình thường cho dễ đọc.
    df['is_anomaly'] = (df['is_anomaly'] == -1).astype(int)
    
    anomalies = df[df['is_anomaly'] == 1]
    
    return df, anomalies
