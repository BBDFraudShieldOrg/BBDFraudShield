import pandas as pd
import plotly.graph_objects as go

def create_merchant_histogram(df):
    if 'MERCHANT_ID' not in df.columns:
        return go.Bar(x=[], y=[], name="Merchant Analysis", visible=False)
    merchant_fraud = df.groupby('MERCHANT_ID')['TX_FRAUD'].mean() * 100
    merchant_fraud = merchant_fraud[merchant_fraud >= merchant_fraud.quantile(0.95)]
    merchant_fraud = merchant_fraud.sort_values(ascending=False).head(10)
    merchant_names = [f"Merchant {i+1}" for i in range(len(merchant_fraud))]
    merchant_ids = merchant_fraud.index.astype(str).tolist()
    return go.Bar(
        x=merchant_names,
        y=merchant_fraud.values,
        name="Merchant Analysis",
        visible=False,
        marker_color='red',
        text=[f'{x:.1f}%' for x in merchant_fraud.values],
        textposition='auto',
        customdata=merchant_ids,
        hovertemplate="<b>%{x}</b><br>ID: %{customdata}<br>Fraud Rate: %{y:.1f}%<extra></extra>"
    )


