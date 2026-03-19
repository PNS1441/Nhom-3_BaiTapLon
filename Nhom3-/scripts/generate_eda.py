import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Thêm src vào path
sys.path.append(os.path.join(os.getcwd(), 'src'))
from builder import load_and_clean_data, build_features

def generate_eda_plots(df, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Set style
    sns.set(style="whitegrid")
    
    # 1. Price Trend (Biểu đồ giá Close theo thời gian)
    plt.figure(figsize=(12, 6))
    plt.plot(df['date'], df['close'], color='blue', label='ADA Close Price')
    plt.title('ADA Close Price Trend (2017 - Current)')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.savefig(os.path.join(output_dir, '01_price_trend.png'))
    plt.close()
    
    # 2. Return Distribution (Biểu đồ phân phối lợi nhuận)
    plt.figure(figsize=(10, 6))
    sns.histplot(df['return'].dropna(), bins=100, kde=True, color='green')
    plt.title('Distribution of Daily Returns')
    plt.xlabel('Daily Return')
    plt.ylabel('Frequency')
    plt.savefig(os.path.join(output_dir, '02_return_distribution.png'))
    plt.close()
    
    # 3. Correlation Heatmap (Ma trận tương quan giữa các đặc trưng)
    plt.figure(figsize=(10, 8))
    corr = df[['close', 'volume', 'return', 'volatility_7d', 'MA_7', 'MA_30', 'momentum_7d']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, '03_correlation_heatmap.png'))
    plt.close()
    
    print(f"EDA plots saved to {output_dir}")

if __name__ == "__main__":
    df_raw = load_and_clean_data('ADA.csv')
    df_features = build_features(df_raw)
    generate_eda_plots(df_features, 'outputs/figures')
