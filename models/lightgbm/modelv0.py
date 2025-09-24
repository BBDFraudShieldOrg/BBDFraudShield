import pandas as pd
import numpy as np
import gc
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

def reduceMemory(df):
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == "float64":
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif col_type == "int64":
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df

def safeReadCsv(path, nrows=None):
    return pd.read_csv(path, nrows=nrows, low_memory=False)

customers = safeReadCsv("./../../data/customers.csv")
terminals = safeReadCsv("./../../data/terminals.csv")
merchants = safeReadCsv("./../../data/merchants.csv")

customers = reduceMemory(customers)
terminals = reduceMemory(terminals)
merchants = reduceMemory(merchants)

train = safeReadCsv("./../../data/transactions_train.csv")
test = safeReadCsv("./../../data/transactions_test.csv")

train = reduceMemory(train)
test = reduceMemory(test)

test_ids = test["TX_ID"].copy()

def prepareTX(df):

    if "TX_TS" in df.columns:
        df["TX_TS"] = pd.to_datetime(df["TX_TS"], errors="coerce")
        df["tx_hour"] = df["TX_TS"].dt.hour.astype("int8")
        df["tx_dow"] = df["TX_TS"].dt.dayofweek.astype("int8")
        df["tx_day"] = df["TX_TS"].dt.day.astype("int8")

    if "TX_AMOUNT" in df.columns:
        df["amt_log1p"] = np.log1p(df["TX_AMOUNT"])

    if "TRANSACTION_GOODS_AND_SERVICES_AMOUNT" in df.columns:
        df["goods_ratio"] = df["TRANSACTION_GOODS_AND_SERVICES_AMOUNT"] / (df["TX_AMOUNT"].replace(0, np.nan))
    if "TRANSACTION_CASHBACK_AMOUNT" in df.columns:
        df["cashback_ratio"] = df["TRANSACTION_CASHBACK_AMOUNT"] / (df["TX_AMOUNT"].replace(0, np.nan))

    if "CARD_EXPIRY_DATE" in df.columns:
        tmp = df["CARD_EXPIRY_DATE"].astype(str).str.split("/", expand=True)
        df["card_expiry_m"] = pd.to_numeric(tmp[0], errors="coerce").fillna(0).astype("int8")
        df["card_expiry_y"] = pd.to_numeric(tmp[1], errors="coerce").fillna(0).astype("int16")

    if "IS_RECURRING_TRANSACTION" in df.columns:
        df["is_recurring"] = df["IS_RECURRING_TRANSACTION"].map(lambda x: 1 if str(x).strip().upper() == "Y" else 0).astype("int8")
    return df

train = prepareTX(train)
test = prepareTX(test)

for col in ["CUSTOMER_ID", "TERMINAL_ID"]:
    if col in train.columns:
        train[col] = train[col].astype(str)
    if col in test.columns:
        test[col] = test[col].astype(str)
    if col in customers.columns:
        customers[col] = customers[col].astype(str)
    if col in terminals.columns:
        terminals[col] = terminals[col].astype(str)

train = train.merge(customers.rename(columns={"CUSTOMER_ID":"CUSTOMER_ID"}), on="CUSTOMER_ID", how="left")
train = train.merge(terminals.rename(columns={"TERMINAL_ID":"TERMINAL_ID"}), on="TERMINAL_ID", how="left", suffixes=("_cust","_term"))
test = test.merge(customers.rename(columns={"CUSTOMER_ID":"CUSTOMER_ID"}), on="CUSTOMER_ID", how="left")
test = test.merge(terminals.rename(columns={"TERMINAL_ID":"TERMINAL_ID"}), on="TERMINAL_ID", how="left", suffixes=("_cust","_term"))

def euclid_dist(df):
    if {"x_customer_id","y_customer_id","x_terminal_id","y_terminal_id"}.issubset(df.columns):
        df["cust_term_dist"] = np.sqrt((df["x_customer_id"] - df["x_terminal_id"])**2 + (df["y_customer_id"] - df["y_terminal_id"])**2).astype("float32")
    else:
        df["cust_term_dist"] = np.nan
    return df

train = euclid_dist(train)
test = euclid_dist(test)

for col in ["CUSTOMER_ID","TERMINAL_ID","MERCHANT_ID"]:
    ag = train.groupby(col).agg({
        "TX_AMOUNT":["count","mean","std"]
    }).fillna(0)
    ag.columns = [f"{col}_tx_{c[1]}" for c in ag.columns]
    ag = ag.reset_index()
    train = train.merge(ag, on=col, how="left")
    test = test.merge(ag, on=col, how="left")

train = reduceMemory(train)
test = reduceMemory(test)
gc.collect()

drop_cols = [
    "TX_ID", "TX_FRAUD", "TX_TS", "CUSTOMER_ID", "TERMINAL_ID", "MERCHANT_ID",
    "CARD_DATA", "CARD_EXPIRY_DATE", "IS_RECURRING_TRANSACTION"
]
features = [c for c in train.columns if c not in drop_cols]

for df in [train, test]:
    for c in df.select_dtypes(include="object").columns:
        if df[c].nunique() < 2000:
            df[c] = df[c].fillna("NA").astype("category")
        else:
            df[c] = df[c].fillna("NA").apply(lambda x: hash(str(x)) & 0xffffffff).astype("int32")

features = [f for f in features if f in test.columns]

X = train[features]
y = train["TX_FRAUD"].astype(int).values
X_test = test[features]

oof = np.zeros(len(X))
preds = np.zeros(len(X_test))

print("Starting model training...")
training_start_time = time.time()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lgb_params = {
    "objective": "binary",
    "boosting": "gbdt",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 128,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "seed": 42,
    "verbosity": -1,
    "n_jobs": -1
}

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"Fold {fold+1}")
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]

    lgb_train = lgb.Dataset(X_tr, label=y_tr, categorical_feature="auto", free_raw_data=False)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train, categorical_feature="auto", free_raw_data=False)

    model = lgb.train(
        lgb_params,
        lgb_train,
        num_boost_round=2000,
        valid_sets=[lgb_train, lgb_val],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )
    oof[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
    preds += model.predict(X_test, num_iteration=model.best_iteration) / skf.n_splits
    fold_auc = roc_auc_score(y_val, oof[val_idx])
    print(f"Fold {fold+1} AUC: {fold_auc:.5f}")

cv_auc = roc_auc_score(y, oof)
print(f"CV AUC (full): {cv_auc:.5f}")

training_end_time = time.time()
training_duration = training_end_time - training_start_time
minutes = int(training_duration // 60)
seconds = int(training_duration % 60)

print(f"Training completed in {minutes} minutes and {seconds} seconds")
print(f"Total training time: {training_duration:.2f} seconds")

submission = pd.DataFrame({
    "TX_ID": test_ids,
    "TX_FRAUD": preds.clip(0,1)
})
submission.to_csv("predictionsV0.csv", index=False)
print("Saved predictionsV0.csv")
