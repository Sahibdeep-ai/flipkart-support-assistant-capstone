"""
compute_subgroups.py — Detailed subgroup performance analysis at t*_rf = 0.42 and t = 0.50
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv("orders_dataset.csv")
model = joblib.load("models/return_risk_model.pkl")

X = df[[c for c in df.columns if c not in ["order_id", "returned"]]]
y = df["returned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

probs = model.predict_proba(X_test)[:, 1]
t_star = 0.42
y_pred_tuned = (probs >= t_star).astype(int)
y_pred_default = (probs >= 0.50).astype(int)

print("=" * 80)
print(f"OVERALL TEST METRICS (N={len(y_test)}, Actual Returns={y_test.sum()} / {y_test.mean():.2%})")
print("=" * 80)
print(f"  At Tuned Threshold (t*_rf = 0.42):")
print(f"    Recall:    {recall_score(y_test, y_pred_tuned):.4f} ({recall_score(y_test, y_pred_tuned)*100:.2f}%)")
print(f"    Precision: {precision_score(y_test, y_pred_tuned):.4f} ({precision_score(y_test, y_pred_tuned)*100:.2f}%)")
print(f"    F1 Score:  {f1_score(y_test, y_pred_tuned):.4f}")
print(f"  At Default Threshold (t = 0.50):")
print(f"    Recall:    {recall_score(y_test, y_pred_default):.4f} ({recall_score(y_test, y_pred_default)*100:.2f}%)")
print(f"    Precision: {precision_score(y_test, y_pred_default):.4f} ({precision_score(y_test, y_pred_default)*100:.2f}%)")
print(f"    F1 Score:  {f1_score(y_test, y_pred_default):.4f}")

test_df = X_test.copy()
test_df["actual_returned"] = y_test
test_df["pred_returned_tuned"] = y_pred_tuned
test_df["pred_returned_default"] = y_pred_default

print("\n" + "=" * 80)
print("1. SUBGROUP BREAKDOWN AT TUNED THRESHOLD (t*_rf = 0.42)")
print("=" * 80)

print("\nBy product_category:")
print(f"  {'Category':20s} {'Total (N)':10s} {'Returns':10s} {'Precision':16s} {'Recall':16s} {'F1':10s}")
print("  " + "-" * 75)
for cat in sorted(test_df["product_category"].unique()):
    sub = test_df[test_df["product_category"] == cat]
    n = len(sub)
    n_pos = sub["actual_returned"].sum()
    p = precision_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    r = recall_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    f = f1_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    print(f"  {cat:20s} {n:<10d} {n_pos:<10d} {p:.4f} ({p*100:5.2f}%)   {r:.4f} ({r*100:5.2f}%)   {f:.4f}")

print("\nBy payment_method:")
print(f"  {'Payment Method':20s} {'Total (N)':10s} {'Returns':10s} {'Precision':16s} {'Recall':16s} {'F1':10s}")
print("  " + "-" * 75)
for pm in sorted(test_df["payment_method"].unique()):
    sub = test_df[test_df["payment_method"] == pm]
    n = len(sub)
    n_pos = sub["actual_returned"].sum()
    p = precision_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    r = recall_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    f = f1_score(sub["actual_returned"], sub["pred_returned_tuned"], zero_division=0)
    print(f"  {pm:20s} {n:<10d} {n_pos:<10d} {p:.4f} ({p*100:5.2f}%)   {r:.4f} ({r*100:5.2f}%)   {f:.4f}")

print("\n" + "=" * 80)
print("2. SUBGROUP BREAKDOWN AT DEFAULT THRESHOLD (t = 0.50)")
print("=" * 80)

print("\nBy product_category:")
print(f"  {'Category':20s} {'Total (N)':10s} {'Returns':10s} {'Precision':16s} {'Recall':16s} {'F1':10s}")
print("  " + "-" * 75)
for cat in sorted(test_df["product_category"].unique()):
    sub = test_df[test_df["product_category"] == cat]
    n = len(sub)
    n_pos = sub["actual_returned"].sum()
    p = precision_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    r = recall_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    f = f1_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    print(f"  {cat:20s} {n:<10d} {n_pos:<10d} {p:.4f} ({p*100:5.2f}%)   {r:.4f} ({r*100:5.2f}%)   {f:.4f}")

print("\nBy payment_method:")
print(f"  {'Payment Method':20s} {'Total (N)':10s} {'Returns':10s} {'Precision':16s} {'Recall':16s} {'F1':10s}")
print("  " + "-" * 75)
for pm in sorted(test_df["payment_method"].unique()):
    sub = test_df[test_df["payment_method"] == pm]
    n = len(sub)
    n_pos = sub["actual_returned"].sum()
    p = precision_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    r = recall_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    f = f1_score(sub["actual_returned"], sub["pred_returned_default"], zero_division=0)
    print(f"  {pm:20s} {n:<10d} {n_pos:<10d} {p:.4f} ({p*100:5.2f}%)   {r:.4f} ({r*100:5.2f}%)   {f:.4f}")
