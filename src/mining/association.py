import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def discretize_for_association(df):
    """Rời rạc hóa (Binning) các đặc trưng để chạy thuật toán Apriori"""
    df_bins = pd.DataFrame()
    
    # 1. Return: UP (>0.02), DOWN (<-0.02), SIDEWAY
    df_bins['return_state'] = pd.cut(df['return'], 
                                     bins=[-float('inf'), -0.02, 0.02, float('inf')],
                                     labels=['Return_DOWN', 'Return_SIDEWAY', 'Return_UP'])
    
    # 2. Volatility: High (> median), Low (<= median)
    vol_median = df['volatility_7d'].median()
    df_bins['volatility_state'] = pd.cut(df['volatility_7d'],
                                         bins=[-float('inf'), vol_median, float('inf')],
                                         labels=['Vol_LOW', 'Vol_HIGH'])
                                         
    # 3. Volume Change: Surge (> 0.2), Drop (< -0.2), Normal
    df_bins['volume_state'] = pd.cut(df['volume_change'],
                                     bins=[-float('inf'), -0.2, 0.2, float('inf')],
                                     labels=['Vol_Drop', 'Vol_Normal', 'Vol_Surge'])
                                     
    # 4. Momentum: Positive (>0), Negative (<=0)
    df_bins['momentum_state'] = pd.cut(df['momentum_7d'],
                                       bins=[-float('inf'), 0, float('inf')],
                                       labels=['Mom_Neg', 'Mom_Pos'])
    
    # One-hot encoding
    df_encoded = pd.get_dummies(df_bins)
    
    return df_encoded
    
def find_association_rules(df_encoded, min_support=0.1, min_conf=0.5):
    """Tìm luật kết hợp từ dữ liệu rời rạc"""
    # mlxtend expects boolean columns
    df_encoded = df_encoded.astype(bool)
    
    # Apriori
    frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    
    if len(frequent_itemsets) == 0:
        return pd.DataFrame()
    
    # Association Rules
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_conf, num_itemsets=2)
    
    # Sắp xếp theo lift giảm dần
    rules = rules.sort_values(by='lift', ascending=False)
    
    return rules
