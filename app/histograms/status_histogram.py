import pandas as pd
import plotly.graph_objects as go

def create_status_histogram(df):
    candidate_columns = [
        'TX_STATUS',
        'TRANSACTION_STATUS',
        'STATUS',
        'AUTH_STATUS',
        'AUTHORISATION_STATUS'
    ]

    status_col = None
    for col in candidate_columns:
        if col in df.columns:
            status_col = col
            break

    if status_col is None:
        return go.Bar(x=[], y=[], name="Transaction Status", visible=False)

    status_fraud = df.groupby(status_col)['TX_FRAUD'].mean() * 100

    return go.Bar(
        x=status_fraud.index.astype(str),
        y=status_fraud.values,
        name="Transaction Status",
        visible=False,
        marker_color='teal',
        text=[f'{x:.1f}%' for x in status_fraud.values],
        textposition='auto'
    )


