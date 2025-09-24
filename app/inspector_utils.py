import pandas as pd
import numpy as np

def _fmt_money(v):
    try:
        n = float(v)
        return f"${n:,.2f}"
    except Exception:
        return str(v)

def _kv_table(pairs):
    rows = []
    for k, v in pairs:
        rows.append(
            f"<tr><th style='text-align:left;padding:4px 8px;background:#f7f7f7'>{k}</th>"
            f"<td style='padding:4px 8px'>{v}</td></tr>"
        )
    return (
        "<table style='border-collapse:collapse;font-family:Inter,Arial,sans-serif;"
        "font-size:13px;width:100%'>"
        + "".join(rows)
        + "</table>"
    )

def create_transaction_report_html(tx_id, data):
    df_train, df_test = data["train"], data["test"]
    df_all = pd.concat(
        [df_train.assign(__split="train"), df_test.assign(__split="test")],
        ignore_index=True,
        sort=False,
    )

    tx = df_all[df_all["TX_ID"].astype(str) == str(tx_id)]
    if tx.empty:
        return f"<p style='color:red;'>TX_ID {tx_id} not found</p>"

    tx = tx.iloc[0]
    prob = float(tx.get("pred_prob", np.nan))
    label = (
        int(tx.get("pred_label", 1 if prob >= 0.5 else 0))
        if not np.isnan(prob)
        else None
    )
    true_label = tx.get("TX_FRAUD", None)

    meta_pairs = [
        ("TX_ID", tx_id),
        ("Split", tx.get("__split", "")),
        ("Customer", tx.get("CUSTOMER_ID", "")),
        ("Terminal", tx.get("TERMINAL_ID", "")),
        ("Merchant", tx.get("MERCHANT_ID", "")),
        ("Amount", _fmt_money(tx.get("TX_AMOUNT", ""))),
        ("Currency", tx.get("TRANSACTION_CURRENCY", "")),
        ("Auth Method", tx.get("CARDHOLDER_AUTH_METHOD", "")),
        ("Card Brand", tx.get("CARD_BRAND", "")),
        ("Type", tx.get("TRANSACTION_TYPE", "")),
        ("Status", tx.get("TRANSACTION_STATUS", "")),
        ("Recurring?", tx.get("IS_RECURRING_TRANSACTION", "")),
        ("Country", tx.get("CARD_COUNTRY_CODE", "")),
        ("Timestamp", str(tx.get("TX_TS", ""))),
        ("Predicted Fraud Prob", f"{prob:.3f}" if not np.isnan(prob) else "N/A"),
        ("Predicted Label", label),
        ("True Label", true_label),
    ]
    header_html = _kv_table(meta_pairs)

    flags = []
    if float(tx.get("TX_AMOUNT", 0)) > 150:
        flags.append("High amount (>150)")
    ts_val = tx.get("TX_TS", None)
    try:
        ts = pd.to_datetime(ts_val)
        if ts.hour == 10:
            flags.append("Transaction at 10 AM")
    except Exception:
        pass
    if str(tx.get("TRANSACTION_TYPE", "")).lower() == "refund":
        flags.append("Refund transaction")
    if str(tx.get("CARD_BRAND", "")).lower() == "discover":
        flags.append("Card brand is Discover")
    if str(tx.get("TRANSACTION_STATUS", "")).lower() == "captured":
        flags.append("Transaction status Captured")
    if str(tx.get("CARDHOLDER_AUTH_METHOD", "")).lower() == "no cvm performed":
        flags.append("Auth method: No CVM performed")
    if str(tx.get("TRANSACTION_CURRENCY", "")).upper() == "GBP":
        flags.append("Currency is GBP")
    if str(tx.get("IS_RECURRING_TRANSACTION", "")).lower() in ["true", "1", "yes"]:
        flags.append("Recurring payment")
    if str(tx.get("CARD_COUNTRY_CODE", "")).upper() == "RO":
        flags.append("Card country is RO")

    risk_summary = " | ".join(flags) if flags else "No obvious risk factors"

    risky = find_high_risk_transactions(data, threshold=0.7)
    risky_rows = "".join(
        f"<tr><td>{r['TX_ID']}</td><td>{r['prob']}</td><td>{' | '.join(r['flags'])}</td></tr>"
        for r in risky
    )
    risky_table = f"""
    <h3 style='margin-top:24px'>Other High-Risk Transactions (prob >= 0.7)</h3>
    <table style='border-collapse:collapse;font-family:Inter,Arial,sans-serif;font-size:13px;width:100%'>
      <tr style='background:#f7f7f7;'>
        <th style='text-align:left;padding:4px 8px'>TX_ID</th>
        <th style='text-align:left;padding:4px 8px'>Fraud Prob</th>
        <th style='text-align:left;padding:4px 8px'>Flags</th>
      </tr>
      {risky_rows}
    </table>
    """ if risky else "<p>No high-risk transactions found.</p>"

    return f"""
    <div style='max-width:1200px;margin:0 auto;font-family:Inter,Arial,sans-serif'>
      <h2>Transaction Overview</h2>
      {header_html}
      <h3 style='margin-top:24px'>Risk Assessment</h3>
      <p>{risk_summary}</p>
      {risky_table}
    </div>
    """

def find_high_risk_transactions(data, threshold=0.7):
    df_train, df_test = data["train"], data["test"]
    df_all = pd.concat([df_train, df_test], ignore_index=True, sort=False)
    risky = df_all[df_all["pred_prob"] >= threshold].copy()
    risky = risky.sort_values("pred_prob", ascending=False)
    results = []
    for _, tx in risky.iterrows():
        tx_id = tx.get("TX_ID", "")
        prob = tx.get("pred_prob", "")
        flags = []
        if float(tx.get("TX_AMOUNT", 0)) > 150:
            flags.append("High amount (>150)")
        if str(tx.get("TRANSACTION_TYPE", "")).lower() == "refund":
            flags.append("Refund transaction")
        if str(tx.get("CARD_BRAND", "")).lower() == "discover":
            flags.append("Card brand is Discover")
        if str(tx.get("TRANSACTION_STATUS", "")).lower() == "captured":
            flags.append("Transaction status Captured")
        if str(tx.get("CARDHOLDER_AUTH_METHOD", "")).lower() == "no cvm performed":
            flags.append("Auth method: No CVM performed")
        if str(tx.get("TRANSACTION_CURRENCY", "")).upper() == "GBP":
            flags.append("Currency is GBP")
        if str(tx.get("IS_RECURRING_TRANSACTION", "")).lower() in ["true", "1", "yes"]:
            flags.append("Recurring payment")
        if str(tx.get("CARD_COUNTRY_CODE", "")).upper() == "RO":
            flags.append("Card country is RO")
        results.append({
            "TX_ID": tx_id,
            "prob": round(float(prob), 3),
            "flags": flags or ["No obvious risk factors"],
        })
    return results


