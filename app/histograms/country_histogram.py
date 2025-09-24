import pandas as pd
import plotly.graph_objects as go

def create_country_histogram(df):
    if 'CARD_COUNTRY_CODE' not in df.columns:
        return go.Bar(x=[], y=[], name="Country Analysis", visible=False)
    country_fraud = df.groupby('CARD_COUNTRY_CODE')['TX_FRAUD'].mean() * 100
    country_fraud = country_fraud.sort_values(ascending=False).head(10)
    return go.Bar(
        x=country_fraud.index,
        y=country_fraud.values,
        name="Country Analysis",
        visible=False,
        marker_color='purple',
        text=[f'{x:.1f}%' for x in country_fraud.values],
        textposition='auto'
    )


