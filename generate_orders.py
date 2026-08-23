"""
generate_orders.py — Flipkart Synthetic Order Dataset Generator
Generates 6,000 synthetic e-commerce orders for return-risk modelling.
Seed is fixed at np.random.default_rng(42) for reproducibility.

Exact Required Schema (13 columns):
  1. order_id
  2. product_category
  3. price_inr
  4. discount_pct
  5. payment_method
  6. customer_tenure_days
  7. num_previous_orders
  8. num_previous_returns
  9. delivery_distance_km
  10. delivery_days
  11. is_weekend_order
  12. rating_given
  13. returned
"""

import numpy as np
import pandas as pd

# ── Fixed seed for reproducibility ──
rng = np.random.default_rng(42)

N = 6000

# ── Category and payment lists ──
categories = ["Electronics", "Clothing", "Footwear", "Home & Kitchen", "Beauty", "Books"]
payment_methods = ["COD", "Credit Card", "Debit Card", "UPI", "Net Banking"]

# ── Generate base features ──
order_id = [f"ORD{str(i).zfill(5)}" for i in range(1, N + 1)]
product_category = rng.choice(categories, N)
price_inr = rng.uniform(200, 50000, N).round(2)
discount_pct = rng.uniform(0, 60, N).round(1)
payment_method = rng.choice(payment_methods, N)
customer_tenure_days = rng.integers(1, 2000, size=N)
num_previous_orders = rng.integers(1, 50, size=N)
num_previous_returns = np.minimum(rng.integers(0, 15, size=N), num_previous_orders)
delivery_distance_km = rng.uniform(1.0, 2500.0, size=N).round(1)
delivery_days = rng.integers(1, 15, size=N)
is_weekend_order = rng.choice([0, 1], N, p=[0.7, 0.3])

# ── Return probability driven by realistic feature interactions ──
return_prob = np.full(N, 0.05)  # base

# Price effect: high-value items returned more often
return_prob += 0.10 * (price_inr > 15000).astype(float)
return_prob += 0.05 * ((price_inr > 5000) & (price_inr <= 15000)).astype(float)

# COD → higher return risk (customers less committed)
cod_mask = np.array([pm == "COD" for pm in payment_method])
return_prob += 0.15 * cod_mask.astype(float)

# High discount → higher return risk (impulse purchases)
return_prob += 0.08 * (discount_pct > 35).astype(float)

# Previous return history is a strong signal
return_prob += 0.025 * num_previous_returns

# New customers → higher return risk
return_prob += 0.06 * (customer_tenure_days < 180).astype(float)

# Long delivery distance / days → higher return risk
return_prob += 0.03 * (delivery_distance_km > 1000).astype(float)
return_prob += 0.04 * (delivery_days > 10).astype(float)

# Category effects
cat_arr = np.array(product_category)
return_prob[cat_arr == "Clothing"] += 0.10
return_prob[cat_arr == "Footwear"] += 0.08
return_prob[cat_arr == "Electronics"] += 0.04
return_prob[cat_arr == "Beauty"] += 0.02

# Add noise to avoid perfectly separable classes
return_prob += rng.normal(0, 0.03, N)
return_prob = np.clip(return_prob, 0.01, 0.90)

returned = rng.binomial(1, return_prob)

# ── Rating with MAR missingness ──
# Rating is independent of returned to prevent target leakage
rating_given = rng.uniform(1.0, 5.0, N).round(1)

# MAR: COD orders have ~22% missing rating, others ~6%
missing_cod = rng.random(N) < 0.22
missing_other = rng.random(N) < 0.06
missing_mask = np.where(cod_mask, missing_cod, missing_other)
rating_given = np.where(missing_mask, np.nan, rating_given)

# ── Assemble DataFrame matching the exact 13 required columns ──
df = pd.DataFrame({
    "order_id": order_id,
    "product_category": product_category,
    "price_inr": price_inr,
    "discount_pct": discount_pct,
    "payment_method": payment_method,
    "customer_tenure_days": customer_tenure_days,
    "num_previous_orders": num_previous_orders,
    "num_previous_returns": num_previous_returns,
    "delivery_distance_km": delivery_distance_km,
    "delivery_days": delivery_days,
    "is_weekend_order": is_weekend_order,
    "rating_given": rating_given,
    "returned": returned,
})

df.to_csv("orders_dataset.csv", index=False)

print(f"[OK] Generated {len(df)} orders with {len(df.columns)} columns.")
print(f"  Columns: {list(df.columns)}")
print(f"  Return rate: {df['returned'].mean():.2%}")
print(f"  Missing ratings overall: {df['rating_given'].isna().mean():.2%}")
print(f"  Missing ratings (COD): {df.loc[df['payment_method']=='COD', 'rating_given'].isna().mean():.2%}")
print(f"  Missing ratings (non-COD): {df.loc[df['payment_method']!='COD', 'rating_given'].isna().mean():.2%}")
