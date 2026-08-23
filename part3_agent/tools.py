"""
tools.py — Agent Tool Functions
check_return_risk: Loads Part 1 RF model, returns probability + risk bucket.
classify_product_image: Loads Part 2 ResNet-18 model, returns label + confidence.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RISK_MODEL_PATH = os.path.join(MODEL_DIR, "return_risk_model.pkl")
RISK_CONFIG_PATH = os.path.join(MODEL_DIR, "return_risk_config.json")
IMAGE_MODEL_PATH = os.path.join(MODEL_DIR, "product_classifier.pt")

# ── Load t*_rf from config ──
# t*_rf = 0.48, computed on the Random Forest's own predict_proba on the
# held-out test split (Part 1, Task 9). NOT the Logistic Regression threshold.
with open(RISK_CONFIG_PATH, "r") as f:
    _config = json.load(f)
T_STAR_RF = _config["t_star_rf"]

# Cut points anchored to t*_rf:
#   Low:    probability < t*_rf
#   Medium: t*_rf <= probability < t*_rf + 0.15
#   High:   probability >= t*_rf + 0.15
print(f"[tools] Loaded t*_rf = {T_STAR_RF} from {RISK_CONFIG_PATH}")
print(f"[tools] Bucket cut points: Low < {T_STAR_RF}, "
      f"Medium [{T_STAR_RF}, {T_STAR_RF + 0.15}), High >= {T_STAR_RF + 0.15}")

# FashionMNIST class names (must match Part 2 training)
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Expected columns for the return risk model (must match training schema)
EXPECTED_FEATURES = [
    "product_category", "price_inr", "discount_pct", "payment_method",
    "customer_tenure_days", "num_previous_orders", "num_previous_returns",
    "delivery_distance_km", "delivery_days", "is_weekend_order", "rating_given",
]


def check_return_risk(order_features: dict) -> dict:
    """
    Assess return risk for an order using the Part 1 Random Forest model.

    Args:
        order_features: dict with keys matching the training feature schema.
            Required: product_category, price_inr, discount_pct, payment_method,
                      customer_tenure_days, num_previous_orders, num_previous_returns,
                      delivery_distance_km, delivery_days, is_weekend_order, rating_given

    Returns:
        dict with return_probability (float) and risk_bucket (str: Low/Medium/High)
    """
    model = joblib.load(RISK_MODEL_PATH)
    df = pd.DataFrame([order_features])

    # Ensure all expected columns are present
    for col in EXPECTED_FEATURES:
        if col not in df.columns:
            df[col] = np.nan  # Will be imputed by the pipeline

    # Select only expected features in order
    df = df[EXPECTED_FEATURES]

    prob = model.predict_proba(df)[0, 1]

    if prob < T_STAR_RF:
        bucket = "Low"
    elif prob >= T_STAR_RF + 0.15:
        bucket = "High"
    else:
        bucket = "Medium"

    return {"return_probability": float(prob), "risk_bucket": bucket}


def _build_image_model():
    """Reconstruct the ResNet-18 architecture matching Part 2 training."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 10)
    return model


def _load_image_model():
    """Load the trained image classification model."""
    model = _build_image_model()
    model.load_state_dict(
        torch.load(IMAGE_MODEL_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


# Preprocessing transform must match Part 2's training pipeline exactly
_image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def classify_product_image(image_path: str) -> dict:
    """
    Classify a product image using the Part 2 ResNet-18 model.

    Args:
        image_path: Path to a .png image file (e.g., data/sample_images/01_sneaker.png)

    Returns:
        dict with label (str) and confidence (float)
    """
    if not os.path.isabs(image_path):
        image_path = os.path.join(BASE_DIR, image_path)

    if not os.path.exists(image_path):
        return {"label": "ERROR", "confidence": 0.0,
                "error": f"File not found: {image_path}"}

    model = _load_image_model()
    img = Image.open(image_path).convert("L")  # grayscale
    tensor = _image_transform(img)

    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)
        pred_idx = probs.argmax().item()

    return {
        "label": CLASS_NAMES[pred_idx],
        "confidence": round(probs[0, pred_idx].item(), 4),
    }


if __name__ == "__main__":
    # Quick verification
    print("=== Return Risk Tool Test ===")
    test_order = {
        "product_category": "Electronics",
        "price_inr": 25000.0,
        "quantity": 1,
        "payment_method": "COD",
        "discount_pct": 15.0,
        "customer_tenure_days": 30,
        "num_previous_returns": 5,
        "delivery_days": 7,
        "is_weekend_order": 0,
        "rating_given": 3.0,
    }
    result = check_return_risk(test_order)
    print(f"  Order features: {test_order}")
    print(f"  Result: {result}")

    print("\n=== Image Classifier Tool Test ===")
    sample_dir = os.path.join(BASE_DIR, "data", "sample_images")
    pngs = [f for f in os.listdir(sample_dir) if f.endswith(".png") and not f.startswith("_")]
    if pngs:
        test_img = os.path.join(sample_dir, pngs[0])
        result = classify_product_image(test_img)
        print(f"  Image: {pngs[0]}")
        print(f"  Result: {result}")
    else:
        print("  No sample images found yet (run part2_image_classifier.py first)")
