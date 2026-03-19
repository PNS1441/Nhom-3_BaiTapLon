import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

def forecast_price(df):
    """Dự báo giá ADA dùng ARIMA cơ bản (Time Series) + Baseline Naive"""
    
    # Sử dụng chuỗi giá đóng cửa
    series = df['close'].values
    
    # Kỹ thuật Walk-forward validation đơn giản trên 30 ngày cuối
    train_size = len(series) - 30
    train, test = series[:train_size], series[train_size:]
    
    # 1. Baseline: Naive Forecast (Giá ngày mai = Giá hôm nay)
    naive_predictions = [train[-1]]
    for i in range(1, len(test)):
        naive_predictions.append(test[i-1])
        
    naive_rmse = np.sqrt(mean_squared_error(test, naive_predictions))
    naive_mae = mean_absolute_error(test, naive_predictions)
    
    # 2. ARIMA (Đơn giản p=5, d=1, q=0)
    history = list(train)
    arima_predictions = []
    
    for t in range(len(test)):
        model = ARIMA(history, order=(5,1,0))
        model_fit = model.fit()
        yhat = model_fit.forecast()[0]
        arima_predictions.append(yhat)
        
        # Thêm giá trị thực tế của ngày t vào history để dự báo t+1
        obs = test[t]
        history.append(obs)
        
    arima_rmse = np.sqrt(mean_squared_error(test, arima_predictions))
    arima_mae = mean_absolute_error(test, arima_predictions)
    
    results = {
        'Baseline_Naive_RMSE': naive_rmse,
        'Baseline_Naive_MAE': naive_mae,
        'ARIMA_RMSE': arima_rmse,
        'ARIMA_MAE': arima_mae
    }
    
    return results, test, arima_predictions
