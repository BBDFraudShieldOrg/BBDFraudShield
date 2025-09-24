import pandas as pd
import numpy as np
import plotly.graph_objects as go

def create_amount_histogram(df):
    df = df[df['TX_AMOUNT'] > 0]

    if df.empty:
        return go.Bar(x=[], y=[], name="Amount Analysis", visible=True)

    max_amount = float(df['TX_AMOUNT'].max())
    num_bins = 8
    edges = np.linspace(0.0, max_amount, num_bins + 1)

    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([0.0, max_amount if max_amount > 0 else 1.0])

    binned = pd.cut(df['TX_AMOUNT'], bins=edges, include_lowest=True, right=True)
    amount_fraud = df.groupby(binned, observed=False)['TX_FRAUD'].mean() * 100

    def fmt_currency(v: float) -> str:
        if v >= 1000:
            return f"${int(round(v)):,}"
        return f"${int(round(v))}"

    bin_labels = []
    for i in range(len(edges) - 1):
        left = edges[i]
        right = edges[i + 1]
        bin_labels.append(f"{fmt_currency(left)}-{fmt_currency(right)}")

    return go.Bar(
        x=bin_labels,
        y=amount_fraud.values,
        name="Amount Analysis",
        visible=True,
        marker_color=['green' if x < 1 else 'orange' if x < 3 else 'red' for x in amount_fraud.values],
        text=[f'{x:.1f}%' for x in amount_fraud.values],
        textposition='auto'
    )


