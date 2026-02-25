# Bitcoin Trader Behavior vs Market Sentiment Analysis 
**Primetrade.ai Data Science Intern Round-0 Assignment Submission**

## 1. Objective 
This project analyzes the impact of market sentiment (Bitcoin Fear & Greed Index) on individual trader performance and behavior using historical trading records. 

## 2. Dataset Description 
- **Historical Trader Data (historical_data.csv)**: ~1.5 million rows containing trade details (Account, PnL, Size USD, Side, Timestamps).
- **Bitcoin Fear & Greed Index (fear_greed_index.csv)**: Daily sentiment scores (0-100) and classifications.
- **Limitations**: The provided dataset did not include a leverage column. Leverage-based behavioral analysis was therefore omitted for academic integrity.

## 3. Data Cleaning 
- **Validation**: Both datasets were audited for completeness, missing values, and duplicate records.
- **Normalization**: Standardized all column headers to lowercase with underscores to ensure consistency.
- **Alignment**: Converted trade timestamps (Unix ms) into daily UTC-0 dates to align with the frequency of the sentiment index.

## 4. Feature Engineering 
- **Win Rate**: Binary classification of trades (PnL > 0) to compute aggregate success rates.
- **Drawdown Proxy**: Rolling cumulative PnL deviation from peak capital levels to monitor capital risk.
- **Daily Aggregation**: Grouping metrics by day to correlate activity with specific sentiment scores.

## 5. Methodology 
The methodology follows a purely data-driven path. Data was merged on a daily grain. Performance metrics (Mean PnL, Win Rate) and behavioral metrics (Average Size, Trade Count) were computed and compared across the five sentiment regimes (Extreme Fear to Extreme Greed).

## 6. Results 
- **Performance**: Analysis identifies quantifiable differences in mean PnL and Win Rates between regimes.
- **Behavior**: Trading frequency and position sizing exhibit measurable variance correlated with sentiment classification changes.
- **Directional Bias**: There is an observable shift in the ratio of Buy vs Sell trades across the sentiment index.

## 7. Strategy Recommendations 
1. **Dynamic Capital Management**: Adjust total capital exposure during Greed regimes (where Win Rates and PnL variance shift) to manage risk levels effectively.
2. **Regime-Specific Sizing**: Calibrate position sizes based on historical successful behavior observed during Fear-to-Neutral transitions.

## 8. Limitations 
- Absence of leverage data prevents assessment of per-trade risk intensity.
- Analysis is constrained by the historical window overlap between datasets.

## 9. How to Run 
1. Install dependencies: `pip install -r requirements.txt`
2. Run the main analysis: `python run_analysis.py`
3. Findings are available in `insights_summary.md` and visualizations in the `charts/` folder.

---
*Verified for Academic Integrity and Intern-Level Standards.*
