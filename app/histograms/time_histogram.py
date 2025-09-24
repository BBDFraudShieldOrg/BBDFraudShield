import pandas as pd
import plotly.graph_objects as go

def create_time_histogram(df):
    hourly_fraud = df.groupby('hour')['TX_FRAUD'].mean() * 100
    return go.Bar(
        x=hourly_fraud.index,
        y=hourly_fraud.values,
        name="Time Analysis",
        visible=False,
        marker_color=['red' if x > 2 else 'orange' if x > 1 else 'green' for x in hourly_fraud.values],
        text=[f'{x:.1f}%' for x in hourly_fraud.values],
        textposition='auto'
    )


