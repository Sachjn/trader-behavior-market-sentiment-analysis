import pandas as pd
import numpy as np
import os

print("Loading datasets...")
fg_df = pd.read_csv('fear_greed_index.csv')
trade_df = pd.read_csv('historical_data.csv')

def clean_cols(df):
    df.columns = [c.lower().strip().replace(' ', '_') for c in df.columns]
    return df

fg_df = clean_cols(fg_df)
trade_df = clean_cols(trade_df)

fg_df = fg_df.loc[:, ~fg_df.columns.duplicated()]
trade_df = trade_df.loc[:, ~trade_df.columns.duplicated()]

fg_df['date'] = pd.to_datetime(fg_df['date']).dt.normalize()
fg_df.rename(columns={'classification': 'sentiment_label'}, inplace=True)
fg_df.dropna(subset=['date', 'sentiment_label'], inplace=True)

trade_df['timestamp'] = pd.to_numeric(trade_df['timestamp'], errors='coerce')
trade_df['date'] = pd.to_datetime(trade_df['timestamp'], unit='ms').dt.normalize()

for col in ['execution_price', 'size', 'leverage', 'closed_pnl']:
    if col in trade_df.columns:
        trade_df[col] = pd.to_numeric(trade_df[col], errors='coerce')

trade_df.dropna(subset=['date', 'closed_pnl'], inplace=True)

fg_subset = fg_df[['date', 'value', 'sentiment_label']].copy()
merged_df = pd.merge(trade_df, fg_subset, on='date', how='inner')

merged_df['is_win'] = merged_df['closed_pnl'] > 0
merged_df['sentiment_label'] = merged_df['sentiment_label'].astype(str).str.strip()

merged_df.to_csv('merged_trades_sentiment.csv', index=False)
print(f"Saved {len(merged_df)} rows to merged_trades_sentiment.csv")
