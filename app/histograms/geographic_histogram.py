import pandas as pd
import plotly.graph_objects as go

def create_geographic_histogram(df):
    if 'distance_binned' not in df.columns:
        return go.Bar(x=[], y=[], name="Geographic Analysis", visible=False)
    distance_fraud = df.groupby('distance_binned', observed=False)['TX_FRAUD'].mean() * 100
    colors = ['darkred', 'red', 'orange', 'yellow', 'lightgreen', 'green', 'darkgreen', 'blue', 'purple', 'brown', 'gray', 'black', 'pink', 'cyan']
    return go.Bar(
        x=distance_fraud.index,
        y=distance_fraud.values,
        name="Geographic Analysis",
        visible=False,
        marker_color=colors[:len(distance_fraud)],
        text=[f'{x:.1f}%' for x in distance_fraud.values],
        textposition='auto'
    )


