import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score

def train_predict_trend(df):
    """Phân lớp dự đoán xu hướng giá (Tăng/Giảm) ngày tiếp theo"""
    
    # Đặc trưng dự báo
    features = ['return', 'volatility_7d', 'MA_7', 'MA_30', 'momentum_7d', 'volume_change']
    X = df[features].copy().fillna(0)
    y = df['target_trend_next_day']
    
    # Chia tập Train/Test theo chuỗi thời gian (80% / 20%)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Huấn luyện mô hình Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    
    # Dự đoán
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    # Đánh giá
    f1 = f1_score(y_test, y_pred, average='macro')
    try:
        auc = roc_auc_score(y_test, y_prob)
    except:
        auc = 0
        
    report = classification_report(y_test, y_pred)
    
    return f1, auc, report, dict(zip(features, rf.feature_importances_)), y_test, y_pred
