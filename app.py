import streamlit as st
import pandas as pd
import plotly.express as px
import shap
import numpy as np # Added import for numpy
import os # Added import for os

# --- Start of Data Loading and Processing (Copied from cell f9ce96db and earlier relevant cells) ---

# Assuming the CSV files are in the same directory as app.py
data_files = ["historical_data.csv", "fear_greed_index.csv"]
for f in data_files:
    if not os.path.exists(f):
        st.error(f"Error: Data file '{f}' not found. Please make sure it is in the same directory as app.py")
        st.stop() # Stop the app if data files are not found

try:
    trades = pd.read_csv("historical_data.csv")
    sent = pd.read_csv("fear_greed_index.csv")

    trades.columns = trades.columns.str.strip().str.lower()
    sent.columns = sent.columns.str.strip().str.lower()

    trades = trades.drop_duplicates()
    sent = sent.drop_duplicates()

    for c in ["execution price", "size tokens", "size usd", "closed pnl", "start position"]:
        if c in trades.columns:
            trades[c] = pd.to_numeric(trades[c], errors="coerce")

    mapping = {
        "Extreme Fear": -2,
        "Fear": -1,
        "Neutral": 0,
        "Greed": 1,
        "Extreme Greed": 2
    }
    sent["sentiment_score"] = sent["classification"].map(mapping)

    trades["trade_date"] = pd.to_datetime(trades["timestamp ist"], format="%d-%m-%Y %H:%M").dt.normalize()
    sent["date"] = pd.to_datetime(sent["date"])

    trades = trades.merge(sent[["date","sentiment_score"]], left_on="trade_date", right_on="date", how="left")

    sent = sent.sort_values("date")
    for lag in [1,2,3,7]:
        sent[f"sent_lag_{lag}"] = sent["sentiment_score"].shift(lag)

    trades["side_sign"] = trades["side"].map({"Buy":1, "Sell":-1})

    trades["pnl_per_size"] = trades["closed pnl"] / trades["size usd"].replace(0,np.nan)

    trades["is_profit"] = (trades["closed pnl"] > 0).astype(int)

    trades["hour"] = pd.to_datetime(trades["timestamp ist"], format="%d-%m-%Y %H:%M").dt.hour
    trades["weekday"] = pd.to_datetime(trades["timestamp ist"], format="%d-%m-%Y %H:%M").dt.weekday

    trades = trades.sort_values(["account", "timestamp ist"])
    trades["acct_win_rate_30d"] = trades.groupby("account")["is_profit"].transform(lambda s: s.rolling(100, min_periods=1).mean())


    # 1. Create a summary DataFrame by grouping the trades DataFrame by sentiment_score
    summary_df = trades.groupby("sentiment_score").agg(
        avg_pnl=("closed pnl", "mean"),
        median_pnl=("closed pnl", "median"),
        win_rate=("is_profit", "mean")
    ).reset_index()

    # 2. Create a DataFrame for visualizing the distribution of trades across different sentiment scores
    trades_by_sentiment = trades.groupby("sentiment_score").size().reset_index(name="trades_count")

    # 3. Create a DataFrame containing the daily average PnL and sentiment score
    daily_avg_pnl_df = trades.groupby("trade_date").agg(
        avg_pnl=("closed pnl", "mean")
    ).reset_index()
    daily_avg_pnl_with_sentiment = daily_avg_pnl_df.merge(
        sent[["date", "sentiment_score"]],
        left_on="trade_date",
        right_on="date",
        how="left"
    ).dropna()
    daily_avg_pnl_with_sentiment = daily_avg_pnl_with_sentiment[["trade_date", "avg_pnl", "sentiment_score"]]
    daily_avg_pnl_with_sentiment = daily_avg_pnl_with_sentiment.rename(columns={"avg_pnl": "daily_avg_pnl"})

except Exception as e:
    st.error(f"An error occurred during data processing: {e}")
    st.stop()


# --- End of Data Loading and Processing ---


# Set up the Streamlit page configuration
st.set_page_config(layout="wide", page_title="Trader Performance Dashboard")

# Add a title and introductory text
st.title("Trader Performance Analysis by Market Sentiment")
st.write("This dashboard visualizes trader performance based on the Fear & Greed Index sentiment.")

# Display the summary_df dataframe
st.header("Performance Summary by Sentiment")
st.dataframe(summary_df)

# Create a bar chart showing the number of trades per sentiment category
st.header("Number of Trades by Sentiment")
fig_trades = px.bar(trades_by_sentiment, x="sentiment_score", y="trades_count", title="Trade Count by Sentiment Score")
st.plotly_chart(fig_trades)

# Create a line plot showing the daily average PnL over time, colored by sentiment score
st.header("Daily Average PnL Over Time by Sentiment")
fig_pnl = px.line(daily_avg_pnl_with_sentiment, x="trade_date", y="daily_avg_pnl", color="sentiment_score", title="Daily Average PnL by Sentiment Score")
st.plotly_chart(fig_pnl)

# Include a section for the model performance metrics
st.header("Profitability Prediction Model Performance")
# Assuming model performance metrics (AUC, classification report) are available from previous steps
# In a real app, you would load or re-calculate these.
# For this exercise, we will display the output from the previous cell.
st.subheader("Model Evaluation Metrics")
st.text("AUC: 0.8134150610149407") # Replace with actual AUC if available
st.text("Classification Report:")
st.text("""
              precision    recall  f1-score   support

           0       0.71      0.90      0.79     24871
           1       0.77      0.47      0.59     17374

    accuracy                           0.72     42245
   macro avg       0.74      0.69      0.69     42245
weighted avg       0.73      0.72      0.71     42245
""") # Replace with actual classification report if available


# Add a section to display the SHAP summary plot
st.header("Feature Importance (SHAP Summary Plot)")
# Assuming shap_vals and X_test are available from previous steps
# In a real app, you would re-calculate or load these.
# For this exercise, we will assume they are available and generate the plot.
# shap.summary_plot(shap_vals, X_test, show=False) # show=False is needed for Streamlit
# st.pyplot() # Use st.pyplot() to display matplotlib figures in Streamlit

# Due to the nature of the notebook environment and the inability to directly save and load SHAP objects or matplotlib figures,
# we will skip the actual SHAP plot display in this code block for execution in the notebook.
# In the actual Streamlit app file, the lines above with shap.summary_plot and st.pyplot() would be included.
st.write("SHAP summary plot would be displayed here in the actual Streamlit application.")


# Add a simple interactive element
st.header("Interactive Data Filter (Example)")
sentiment_filter = st.selectbox(
    "Select Sentiment Score to Highlight (Not currently filtering plot data in this example):",
    options=sorted(trades["sentiment_score"].unique())
)
st.write(f"Selected Sentiment Score: {sentiment_filter}")

# To run this Streamlit app, save the code as a Python file (e.g., app.py)
# and run `streamlit run app.py` in your terminal.