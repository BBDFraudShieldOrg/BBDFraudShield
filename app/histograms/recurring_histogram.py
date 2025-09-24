import pandas as pd
import numpy as np
import plotly.graph_objects as go

def create_recurring_histogram(df):
    if 'IS_RECURRING_TRANSACTION' not in df.columns:
        return go.Bar(x=[], y=[], name="Recurring Transactions", visible=False)

    def to_bool(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            if value == 1:
                return True
            if value == 0:
                return False
            return np.nan
        s = str(value).strip().lower()
        if s in {'true'}:
            return True
        if s in {'false', 'fal'}:
            return False
        return np.nan

    coerced = df['IS_RECURRING_TRANSACTION'].apply(to_bool)
    valid_mask = coerced.isin([True, False])
    if not valid_mask.any():
        return go.Bar(x=[], y=[], name="Recurring Transactions", visible=False)

    df_valid = df.loc[valid_mask].copy()
    df_valid['__rec_bool'] = coerced.loc[valid_mask]

    recurring_fraud = df_valid.groupby('__rec_bool', observed=False)['TX_FRAUD'].mean() * 100
    order = [False, True]
    recurring_fraud = recurring_fraud.reindex([b for b in order if b in recurring_fraud.index])

    return go.Bar(
        x=[str(x) for x in recurring_fraud.index.tolist()],
        y=recurring_fraud.values,
        name="Recurring Transactions",
        visible=False,
        marker_color=['blue', 'red'],
        text=[f'{x:.1f}%' for x in recurring_fraud.values],
        textposition='auto'
    )


