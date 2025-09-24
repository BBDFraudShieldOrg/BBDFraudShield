from flask import Flask, request, render_template_string
import os, sys
import plotly.graph_objects as go

from app.data_loader import load_and_prepare_data
from app.histograms.amount_histogram import create_amount_histogram
from app.histograms.time_histogram import create_time_histogram
from app.histograms.geographic_histogram import create_geographic_histogram
from app.histograms.payment_histogram import create_payment_histogram
from app.histograms.card_histogram import create_card_histogram
from app.histograms.status_histogram import create_status_histogram
from app.histograms.auth_histogram import create_auth_histogram
from app.histograms.currency_histogram import create_currency_histogram
from app.histograms.recurring_histogram import create_recurring_histogram
from app.histograms.country_histogram import create_country_histogram
from app.histograms.merchant_histogram import create_merchant_histogram
from app.histograms.summary_histogram import create_summary_histogram
from app.inspector_utils import create_transaction_report_html, find_high_risk_transactions

app = Flask(__name__)
_data_cache = None

PAGE = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Fraud App - Dashboard & Inspector</title>
  <style>
    body { font-family: Inter, Arial, sans-serif; margin: 20px; }
    .wrap { max-width: 1300px; margin: 0 auto; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; align-items: start; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 16px; background: #fff; }
    .card h3 { margin-top: 0; }
    input[type=text] { padding: 8px; width: 260px; }
    button { padding: 8px 14px; margin-left: 8px; }
    .error { color: #b00020; margin-top: 12px; }
    table { border-collapse: collapse; width: 100%; margin-top: 12px; font-size: 13px; }
    th, td { border: 1px solid #ccc; padding: 6px; text-align: left; }
    th { background: #f7f7f7; }
  </style>
</head>
<body>
  <div class="wrap">
    <h2>Fraud Analysis Dashboard & Transaction Inspector</h2>
    <form method="GET" action="/">
      <label for="tx">TX_ID:</label>
      <input id="tx" name="tx_id" value="{{ tx_id or '' }}" />
      <button type="submit">Inspect</button>
    </form>
    {% if error %}
      <div class="error">{{ error }}</div>
    {% endif %}

    <div class="grid" style="margin-top:20px;">
      <div class="card">
        <h3>Fraud Analysis Dashboard</h3>
        {{ dashboard_html | safe }}
      </div>
      <div class="card">
        <h3>Transaction Overview</h3>
        {% if report_html %}
          {{ report_html | safe }}
        {% else %}
          <p>Enter a TX_ID above to view the transaction overview.</p>
        {% endif %}
        <h3 style="margin-top:24px">High-Risk Transactions (prob ≥ {{ threshold }})</h3>
        {% if high_risk and high_risk|length > 0 %}
          <table>
            <tr><th>TX_ID</th><th>Fraud Prob</th><th>Flags</th></tr>
            {% for item in high_risk %}
              <tr>
                <td>{{ item.TX_ID }}</td>
                <td>{{ item.prob }}</td>
                <td>{{ item.flags | join(' | ') }}</td>
              </tr>
            {% endfor %}
          </table>
        {% else %}
          <p>No high-risk transactions found.</p>
        {% endif %}
      </div>
    </div>
  </div>
</body>
</html>
"""

def _get_data():
    global _data_cache
    if _data_cache is None:
        _data_cache = load_and_prepare_data()
    return _data_cache


def _build_dashboard_html(df) -> str:
    fig = go.Figure()
    fig.update_layout(
        title="Fraud Analysis Dashboard",
        title_x=0.5,
        height=800,
        width=900,
        template="plotly_white",
        updatemenus=[
            dict(
                buttons=list([
                    dict(args=[{"visible": [True, False, False, False, False, False, False, False, False, False, False, False]}], label="Amount Analysis", method="update"),
                    dict(args=[{"visible": [False, True, False, False, False, False, False, False, False, False, False, False]}], label="Time Analysis", method="update"),
                    dict(args=[{"visible": [False, False, True, False, False, False, False, False, False, False, False, False]}], label="Geographic Analysis", method="update"),
                    dict(args=[{"visible": [False, False, False, True, False, False, False, False, False, False, False, False]}], label="Payment Methods", method="update"),
                    dict(args=[{"visible": [False, False, False, False, True, False, False, False, False, False, False, False]}], label="Card Brands", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, True, False, False, False, False, False, False]}], label="Transaction Status", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, True, False, False, False, False, False]}], label="Auth Methods", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, False, True, False, False, False, False]}], label="Currency Analysis", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, False, False, True, False, False, False]}], label="Recurring Transactions", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, False, False, False, True, False, False]}], label="Country Analysis", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, False, False, False, False, True, False]}], label="Merchant Analysis", method="update"),
                    dict(args=[{"visible": [False, False, False, False, False, False, False, False, False, False, False, True]}], label="Summary Statistics", method="update"),
                ]),
                direction="up",
                pad={"r": 10, "t": 10, "b": 10},
                showactive=True,
                x=0.5,
                xanchor="center",
                y=-0.15,
                yanchor="top",
                bgcolor="lightgray",
                bordercolor="black",
                borderwidth=1,
                font=dict(size=14, color="black"),
            )
        ],
    )

    fig.add_trace(create_amount_histogram(df))
    fig.add_trace(create_time_histogram(df))
    fig.add_trace(create_geographic_histogram(df))
    fig.add_trace(create_payment_histogram(df))
    fig.add_trace(create_card_histogram(df))
    fig.add_trace(create_status_histogram(df))
    fig.add_trace(create_auth_histogram(df))
    fig.add_trace(create_currency_histogram(df))
    fig.add_trace(create_recurring_histogram(df))
    fig.add_trace(create_country_histogram(df))
    fig.add_trace(create_merchant_histogram(df))
    fig.add_trace(create_summary_histogram(df))

    fig.update_layout(xaxis_title="", yaxis_title="Fraud Rate (%)", showlegend=False, margin=dict(b=100))

    return fig.to_html(full_html=False, include_plotlyjs='cdn')


@app.route("/", methods=["GET"])
def index():
    data = _get_data()
    df = data["train"].copy()

    dashboard_html = _build_dashboard_html(df)

    tx_id = request.args.get("tx_id")
    report_html = None
    error = None
    if tx_id:
        try:
            report_html = create_transaction_report_html(tx_id, data)
        except Exception as e:
            error = str(e)

    threshold = 0.7
    high_risk = find_high_risk_transactions(data, threshold=threshold)

    return render_template_string(
        PAGE,
        dashboard_html=dashboard_html,
        report_html=report_html,
        error=error,
        tx_id=tx_id,
        high_risk=high_risk,
        threshold=threshold,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
