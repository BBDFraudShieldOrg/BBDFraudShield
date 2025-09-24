import pandas as pd
import plotly.graph_objects as go

def create_payment_histogram(df):
    if 'TRANSACTION_TYPE' not in df.columns:
        return go.Bar(x=[], y=[], name="Payment Methods", visible=False)
    payment_fraud = df.groupby('TRANSACTION_TYPE')['TX_FRAUD'].mean() * 100
    return go.Bar(
        x=payment_fraud.index,
        y=payment_fraud.values,
        name="Payment Methods",
        visible=False,
        marker_color='purple',
        text=[f'{x:.1f}%' for x in payment_fraud.values],
        textposition='auto'
    )


