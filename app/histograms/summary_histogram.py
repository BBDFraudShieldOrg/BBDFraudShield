import pandas as pd
import numpy as np
import plotly.graph_objects as go

def create_summary_histogram(df):
    total_fraud_rate = df['TX_FRAUD'].mean() * 100
    avg_fraud_amount = df[df['TX_FRAUD'] == 1]['TX_AMOUNT'].mean()
    avg_normal_amount = df[df['TX_FRAUD'] == 0]['TX_AMOUNT'].mean()
    total_transactions = len(df)
    total_fraud = df['TX_FRAUD'].sum()

    hourly_fraud = df.groupby('hour')['TX_FRAUD'].mean() * 100

    valid_amounts = df[df['TX_AMOUNT'] > 0]['TX_AMOUNT']
    if valid_amounts.empty:
        edges = np.array([0.0, 1.0])
    else:
        max_amount = float(valid_amounts.max())
        num_bins = 8
        edges = np.linspace(0.0, max_amount, num_bins + 1)
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([0.0, max_amount if max_amount > 0 else 1.0])

    amount_bins = pd.cut(df['TX_AMOUNT'], bins=edges, include_lowest=True, right=True)
    amount_fraud = df.groupby(amount_bins, observed=False)['TX_FRAUD'].mean() * 100

    def fmt_currency(v: float) -> str:
        if v >= 1000:
            return f"${int(round(v)):,}"
        return f"${int(round(v))}"

    bin_labels = []
    for i in range(len(edges) - 1):
        left = edges[i]
        right = edges[i + 1]
        bin_labels.append(f"{fmt_currency(left)}-{fmt_currency(right)}")
    summary_text = f"""
    <b>FRAUD SUMMARY STATISTICS</b><br><br>
    Total Transactions: {total_transactions:,}<br>
    Total Fraud Cases: {total_fraud:,}<br>
    Overall Fraud Rate: {total_fraud_rate:.2f}%<br><br>
    Average Fraud Amount: ${avg_fraud_amount:.2f}<br>
    Average Normal Amount: ${avg_normal_amount:.2f}<br>
    Fraud Amount Ratio: {avg_fraud_amount/avg_normal_amount:.1f}x<br><br>
    Peak Fraud Hour: {hourly_fraud.idxmax()}:00<br>
    Highest Risk Amount: {bin_labels[amount_fraud.values.argmax()]}<br>
    """

    return go.Bar(
        x=['Summary'],
        y=[total_fraud_rate],
        name="Summary Statistics",
        visible=False,
        marker_color='gold',
        text=[summary_text],
        textposition='inside'
    )


