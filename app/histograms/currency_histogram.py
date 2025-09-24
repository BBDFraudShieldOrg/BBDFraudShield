import pandas as pd
import plotly.graph_objects as go

def create_currency_histogram(df):
    if 'TRANSACTION_CURRENCY' not in df.columns:
        return go.Bar(x=[], y=[], name="Currency Analysis", visible=False)
    currency_fraud = df.groupby('TRANSACTION_CURRENCY')['TX_FRAUD'].mean() * 100
    return go.Bar(
        x=currency_fraud.index,
        y=currency_fraud.values,
        name="Currency Analysis",
        visible=False,
        marker_color='green',
        text=[f'{x:.1f}%' for x in currency_fraud.values],
        textposition='auto'
    )


