import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
PREDS_PATH = os.path.join(BASE_DIR, "predictionsV0.csv")

def load_and_prepare_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "transactions_train.csv"), low_memory=False)
    test = pd.read_csv(os.path.join(DATA_DIR, "transactions_test.csv"), low_memory=False)
    customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))
    terminals = pd.read_csv(os.path.join(DATA_DIR, "terminals.csv"))
    merchants = pd.read_csv(os.path.join(DATA_DIR, "merchants.csv"))
    preds = pd.read_csv(PREDS_PATH)

    if "y_terminal__id" in terminals.columns and "y_terminal_id" not in terminals.columns:
        terminals = terminals.rename(columns={"y_terminal__id": "y_terminal_id"})

    test = test.merge(preds, on="TX_ID", how="left", validate="one_to_one")
    test = test.rename(columns={"TX_FRAUD": "pred_prob"})
    test["pred_label"] = (test["pred_prob"] >= 0.5).astype(int)

    def engineer_features(df):
        df = df.copy()

        if "TX_TS" in df.columns:
            df["TX_TS"] = pd.to_datetime(df["TX_TS"], errors="coerce")
            df["hour"] = df["TX_TS"].dt.hour
            df["day_of_week"] = df["TX_TS"].dt.dayofweek
            df["day_of_month"] = df["TX_TS"].dt.day
            df["month"] = df["TX_TS"].dt.month
            df["is_weekend"] = df["day_of_week"].isin([5, 6])
            df["is_night"] = df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5])
            df["is_business_hours"] = df["hour"].between(9, 17)

        if "TX_AMOUNT" in df.columns:
            df["amount_log"] = np.log1p(df["TX_AMOUNT"])
            df["amount_binned"] = pd.cut(
                df["TX_AMOUNT"],
                bins=[0, 10, 50, 100, 500, 1000, float('inf')],
                labels=['Micro', 'Small', 'Medium', 'Large', 'XL', 'XXL']
            )

        if all(col in df.columns for col in ["CUSTOMER_ID", "TERMINAL_ID"]):
            df = df.merge(customers, on="CUSTOMER_ID", how="left")
            df = df.merge(terminals, on="TERMINAL_ID", how="left")

            if all(col in df.columns for col in ["x_customer_id", "y_customer_id", "x_terminal_id", "y_terminal_id"]):
                dx = df["x_customer_id"] - df["x_terminal_id"]
                dy = df["y_customer_id"] - df["y_terminal_id"]
                df["distance"] = np.sqrt(dx**2 + dy**2)
                df["distance_binned"] = pd.cut(
                    df["distance"],
                    bins=[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 10, 20, 50, float('inf')],
                    labels=['0-0.5', '0.5-1', '1-1.5', '1.5-2', '2-2.5', '2.5-3', '3-3.5', '3.5-4', '4-4.5', '4.5-5', '5-10', '10-20', '20-50', '50+']
                )

        return df

    train_eng = engineer_features(train)
    test_eng = engineer_features(test)

    return {
        'train': train_eng,
        'test': test_eng,
        'customers': customers,
        'terminals': terminals,
        'merchants': merchants
    }


