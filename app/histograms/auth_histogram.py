import pandas as pd
import plotly.graph_objects as go

def create_auth_histogram(df):
    if 'CARDHOLDER_AUTH_METHOD' not in df.columns:
        return go.Bar(x=[], y=[], name="Auth Methods", visible=False)
    auth_fraud = df.groupby('CARDHOLDER_AUTH_METHOD')['TX_FRAUD'].mean() * 100
    return go.Bar(
        x=auth_fraud.index,
        y=auth_fraud.values,
        name="Auth Methods",
        visible=False,
        marker_color='red',
        text=[f'{x:.1f}%' for x in auth_fraud.values],
        textposition='auto'
    )


