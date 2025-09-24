import pandas as pd
import plotly.graph_objects as go

def create_card_histogram(df):
    if 'CARD_BRAND' not in df.columns:
        return go.Bar(x=[], y=[], name="Card Brands", visible=False)
    card_fraud = df.groupby('CARD_BRAND')['TX_FRAUD'].mean() * 100
    return go.Bar(
        x=card_fraud.index,
        y=card_fraud.values,
        name="Card Brands",
        visible=False,
        marker_color='blue',
        text=[f'{x:.1f}%' for x in card_fraud.values],
        textposition='auto'
    )


