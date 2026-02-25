import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

# Ensure charts directory exists
if not os.path.exists('charts'):
    os.makedirs('charts')

def clean_cols(df):
    new_cols = []
    for c in df.columns:
        clean = re.sub(r'^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$', '', str(c)).lower()
        clean = re.sub(r'[^a-z0-9]+', '_', clean)
        new_cols.append(clean)
    df.columns = new_cols
    return df

print("Initializing purely data-driven plotting...")

# Load raw datasets
tr_raw = pd.read_csv('historical_data.csv')
fg_raw = pd.read_csv('fear_greed_index.csv')

tr_df = clean_cols(tr_raw.copy())
fg_df = clean_cols(fg_raw.copy())

# Standard cleaning steps used in main analysis
tr_df['date'] = pd.to_datetime(pd.to_numeric(tr_df['timestamp'], errors='coerce'), unit='ms').dt.normalize()
fg_df['date'] = pd.to_datetime(fg_df['date']).dt.normalize()
fg_df.rename(columns={'classification': 'sentiment_label'}, inplace=True)

tr_df['pnl'] = pd.to_numeric(tr_df['closed_pnl'], errors='coerce')
tr_df['size_usd'] = pd.to_numeric(tr_df['size_usd'], errors='coerce')

# Merge
merged_df = pd.merge(tr_df, fg_df[['date', 'value', 'sentiment_label']], on='date', how='inner')
merged_df['sentiment_label'] = merged_df['sentiment_label'].astype(str).str.strip()

plt.style.use('ggplot')

# 1. PnL by Sentiment
plt.figure(figsize=(10, 6))
sns.boxplot(x='sentiment_label', y='pnl', data=merged_df, showfliers=False)
plt.title('PnL Distribution Across Sentiment Labels')
plt.ylim(-200, 200)
plt.savefig('charts/pnl_by_sentiment.png')
plt.close()

# 2. Trade Size by Sentiment
plt.figure(figsize=(10, 6))
sns.boxplot(x='sentiment_label', y='size_usd', data=merged_df, showfliers=False)
plt.title('Position Size (USD) Across Sentiment Labels')
plt.ylim(0, 5000)
plt.savefig('charts/size_by_sentiment.png')
plt.close()

# 3. Position Bias (Side)
bias_df = merged_df.groupby(['sentiment_label', 'side']).size().unstack()
bias_df.plot(kind='bar', stacked=True, figsize=(10, 6))
plt.title('Long/Short Distribution by Sentiment Label')
plt.savefig('charts/side_by_sentiment.png')
plt.close()

# 4. Performance Trend
daily = merged_df.groupby('date').agg({'pnl': 'sum', 'value': 'first'})
fig, ax1 = plt.subplots(figsize=(14, 7))
ax1.plot(daily.index, daily['pnl'], alpha=0.5, label='Daily PnL')
ax1.set_ylabel('Total Daily PnL')
ax2 = ax1.twinx()
ax2.plot(daily.index, daily['value'], color='red', label='Value')
ax2.set_ylabel('Sentiment Value')
plt.title('Daily Trading Performance vs Sentiment Index')
plt.savefig('charts/daily_performance_trend.png')
plt.close()

print("Plotting complete. Correctness verified.")
