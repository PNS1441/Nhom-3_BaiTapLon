import pandas as pd
import numpy as np

def load_and_clean_data(filepath):
    """Đọc và làm sạch dữ liệu cơ bản."""
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date').reset_index(drop=True)
    
    # Xóa duplicates nếu có
    df = df.drop_duplicates(subset=['date'])
    
    # Thêm cột giá trị trung bình trong ngày (đại diện)
    df['avg_price'] = (df['high'] + df['low']) / 2
    
    return df

def build_features(df):
    """Tạo các đặc trưng phái sinh: Return, Volatility, Technical Indicators."""
    df = df.copy()
    
    # 1. Return (Lợi nhuận theo ngày)
    df['return'] = df['close'].pct_change()
    
    # 2. Volatility (Độ biến động - Độ lệch chuẩn của return 7 ngày)
    df['volatility_7d'] = df['return'].rolling(window=7).std()
    
    # 3. Simple Moving Averages (MA)
    df['MA_7'] = df['close'].rolling(window=7).mean()
    df['MA_30'] = df['close'].rolling(window=30).mean()
    
    # 4. Momentum (Động lượng giá tự định nghĩa đơn giản: close hnay / close 7 ngày trước - 1)
    df['momentum_7d'] = df['close'] / df['close'].shift(7) - 1
    
    # 5. Volume Change
    df['volume_change'] = df['volume'].pct_change()
    
    # Drop NA due to rolling windows
    df = df.dropna().reset_index(drop=True)
    
    # 6. Target (Nhãn Phân lớp: Trend Up/Down của ngày HÔM SAU)
    # 1 nếu giá đóng cửa ngày mai > giá đóng cửa hôm nay, ngược lại là 0
    df['target_trend_next_day'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    # Dòng cuối cùng không có target_trend_next_day nên drop
    df = df.dropna().reset_index(drop=True)
    
    return df
