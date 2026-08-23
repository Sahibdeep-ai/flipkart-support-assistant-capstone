"""
verify_sync.py — One-shot consistency check across the whole pipeline.
Run from the repo root: python verify_sync.py
"""

import os
import json
import joblib
import pandas as pd
from datetime import datetime

print("=" * 70)
print("1. DATASET CHECK")
print("=" * 70)
df = pd.read_csv("orders_dataset.csv")
print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
print(f"Column names: {list(df.columns)}")
print(f"Return rate: {df['returned'].mean():.4f} ({df['returned'].mean()*100:.2f}%)")
print(f"Missing rating_given: {df['rating_given'].isna().mean()*100:.2f}%")
cod_missing = df.loc[df['payment_method'] == 'COD', 'rating_given'].isna().mean()
noncod_missing = df.loc[df['payment_method'] != 'COD', 'rating_given'].isna().mean()
print(f"Missing (COD): {cod_missing*100:.2f}% | Missing (non-COD): {noncod_missing*100:.2f}%")
print(f"orders_dataset.csv last modified: {datetime.fromtimestamp(os.path.getmtime('orders_dataset.csv'))}")

print()
print("=" * 70)
print("2. MODEL FILE CHECK")
print("=" * 70)
model_path = "models/return_risk_model.pkl"
print(f"{model_path} last modified: {datetime.fromtimestamp(os.path.getmtime(model_path))}")
model = joblib.load(model_path)
print(f"Model type: {type(model.named_steps['classifier']) if hasattr(model, 'named_steps') and 'classifier' in model.named_steps else type(model.named_steps['clf']) if hasattr(model, 'named_steps') and 'clf' in model.named_steps else type(model)}")

print()
print("=" * 70)
print("3. FEATURE IMPORTANCE CHECK (top 5)")
print("=" * 70)
try:
    clf = model.named_steps.get('classifier') or model.named_steps.get('clf')
    prep = model.named_steps.get('preprocessor') or model.named_steps.get('prep')
    feature_names = prep.get_feature_names_out()
    importances = clf.feature_importances_
    top5_idx = importances.argsort()[::-1][:5]
    for i in top5_idx:
        print(f"  {feature_names[i]}: {importances[i]:.4f}")
except Exception as e:
    print(f"Could not extract feature importances automatically: {e}")
    print("Check manually against your pipeline's actual step names.")

print()
print("=" * 70)
print("4. t*_rf CHECK — recompute fresh, don't trust a hardcoded value")
print("=" * 70)
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

X = df[[c for c in df.columns if c not in ['order_id', 'returned']]]
y = df['returned']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
probs = model.predict_proba(X_te)[:, 1]

best_t, best_f1 = 0.5, 0
for t in [i / 100 for i in range(10, 91, 2)]:
    f1 = f1_score(y_te, (probs >= t).astype(int))
    if f1 > best_f1:
        best_f1, best_t = f1, t
print(f"Freshly recomputed t*_rf = {best_t:.2f} (F1 = {best_f1:.4f})")
print(">> Compare this to whatever t*_rf value is hardcoded in part3_agent/tools.py")
print(">> and whatever is written in README.md / PROJECT_MANUAL.md. All three must match.")

print()
print("=" * 70)
print("5. TOOL SPOT-CHECK — check_return_risk vs direct predict_proba")
print("=" * 70)
try:
    import sys
    sys.path.insert(0, os.path.abspath("part3_agent"))
    from tools import check_return_risk  # adjust import path if needed

    sample_row = X_te.iloc[0].to_dict()
    direct_prob = model.predict_proba(pd.DataFrame([sample_row]))[0, 1]
    tool_result = check_return_risk(sample_row)
    print(f"Direct predict_proba: {direct_prob:.4f}")
    print(f"Tool output: {tool_result}")
    match = abs(direct_prob - tool_result.get('return_probability', -1)) < 1e-6
    print(f"MATCH: {'[OK] YES' if match else '[FAIL] NO — investigate immediately'}")
except Exception as e:
    print(f"Could not run tool spot-check automatically: {e}")
    print("Run this comparison manually — this is a required acceptance criterion.")

print()
print("=" * 70)
print("6. TRANSCRIPT FRESHNESS CHECK")
print("=" * 70)
transcript_dir = "transcripts"
if os.path.isdir(transcript_dir):
    model_mtime = os.path.getmtime(model_path)
    for fname in sorted(os.listdir(transcript_dir)):
        fpath = os.path.join(transcript_dir, fname)
        t_mtime = os.path.getmtime(fpath)
        stale = t_mtime < model_mtime
        flag = "[WARN] STALE — older than current model" if stale else "[OK] fresh"
        print(f"  {fname:35s}: {datetime.fromtimestamp(t_mtime)} — {flag}")
else:
    print("transcripts/ directory not found — check path")

print("=" * 70)
print("DONE — review any FAIL or WARN flags above before considering this synced")
print("=" * 70)
