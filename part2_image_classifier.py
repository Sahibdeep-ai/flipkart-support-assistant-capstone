"""
part2_image_classifier.py - Product Image Categoriser via Transfer Learning
Tasks 1-8: FashionMNIST with ResNet-18 transfer learning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image
import os
import warnings
warnings.filterwarnings("ignore")

# FashionMNIST class names
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================
# TASK 1: Load the Dataset
# ============================================================
print("=" * 70)
print("TASK 1: LOAD FashionMNIST DATASET")
print("=" * 70)

# Basic transform for initial loading
base_transform = transforms.ToTensor()

full_train_dataset = torchvision.datasets.FashionMNIST(
    root="./data/fashionmnist", train=True, download=True, transform=base_transform
)
test_dataset = torchvision.datasets.FashionMNIST(
    root="./data/fashionmnist", train=False, download=True, transform=base_transform
)

# Stratified validation split: carve 5000 from training set
train_labels = [full_train_dataset[i][1] for i in range(len(full_train_dataset))]
train_indices, val_indices = train_test_split(
    np.arange(len(full_train_dataset)),
    test_size=5000,
    random_state=42,
    stratify=train_labels,
)

train_subset = Subset(full_train_dataset, train_indices)
val_subset = Subset(full_train_dataset, val_indices)

print(f"Full training set:  {len(full_train_dataset)} images")
print(f"Training split:     {len(train_subset)} images")
print(f"Validation split:   {len(val_subset)} images")
print(f"Test set:           {len(test_dataset)} images")

# ============================================================
# TASK 2: Preprocess for Pretrained Backbone
# ============================================================
print("\n" + "=" * 70)
print("TASK 2: PREPROCESSING FOR ResNet-18")
print("=" * 70)

# ResNet-18 expects 224x224 RGB images normalized with ImageNet stats.
# FashionMNIST is 28x28 grayscale, so we:
#   1. Replicate grayscale channel to 3 channels
#   2. Resize to 224x224
#   3. Normalize with ImageNet mean/std
preprocess_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),  # 1ch -> 3ch
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

print("Preprocessing pipeline:")
print("  1. Resize: 28x28 -> 224x224 (ResNet-18 expected input size)")
print("  2. Grayscale -> 3-channel RGB (replicate single channel)")
print("  3. Normalize with ImageNet stats: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]")

# Re-create datasets with the proper transform
full_train_preprocessed = torchvision.datasets.FashionMNIST(
    root="./data/fashionmnist", train=True, download=False, transform=preprocess_transform
)
test_preprocessed = torchvision.datasets.FashionMNIST(
    root="./data/fashionmnist", train=False, download=False, transform=preprocess_transform
)

train_preprocessed = Subset(full_train_preprocessed, train_indices)
val_preprocessed = Subset(full_train_preprocessed, val_indices)

# ============================================================
# TASK 3: Build Transfer-Learning Model (Cached Features)
# ============================================================
print("\n" + "=" * 70)
print("TASK 3: TRANSFER LEARNING - CACHED FEATURE EXTRACTION")
print("=" * 70)

# Load pretrained ResNet-18
backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

# Freeze all backbone layers
for param in backbone.parameters():
    param.requires_grad = False

# Remove the final FC layer — we'll use the backbone as a feature extractor
# The output of avgpool is 512-dimensional
backbone.fc = nn.Identity()
backbone.eval()
backbone = backbone.to(DEVICE)

print("Loaded pretrained ResNet-18 (ImageNet weights)")
print("Frozen all backbone layers")
print("Replaced fc with Identity for feature extraction")
print(f"Feature vector dimension: 512")


def extract_features(dataset, batch_size=128):
    """Extract cached feature vectors from the frozen backbone."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_features = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            features = backbone(images)
            all_features.append(features.cpu())
            all_labels.append(labels)
    return torch.cat(all_features), torch.cat(all_labels)


print("\nExtracting cached features (this avoids re-running backbone every epoch)...")
print("  Extracting training features...")
train_features, train_labels_tensor = extract_features(train_preprocessed)
print(f"  Training: {train_features.shape}")
print("  Extracting validation features...")
val_features, val_labels_tensor = extract_features(val_preprocessed)
print(f"  Validation: {val_features.shape}")
print("  Extracting test features...")
test_features, test_labels_tensor = extract_features(test_preprocessed)
print(f"  Test: {test_features.shape}")

# Build a small classification head
head = nn.Linear(512, 10).to(DEVICE)

# Training setup
BATCH_SIZE = 128
LR = 1e-3
EPOCHS = 15

optimizer = optim.Adam(head.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

print(f"\nTraining head: Adam, lr={LR}, batch_size={BATCH_SIZE}, epochs={EPOCHS}")

# Create simple TensorDataset and DataLoader for cached features
train_ds = torch.utils.data.TensorDataset(train_features, train_labels_tensor)
val_ds = torch.utils.data.TensorDataset(val_features, val_labels_tensor)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

best_val_acc = 0.0
for epoch in range(EPOCHS):
    # Train
    head.train()
    train_correct = 0
    train_total = 0
    for feats, labels in train_loader:
        feats, labels = feats.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        logits = head(feats)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        train_correct += (logits.argmax(1) == labels).sum().item()
        train_total += labels.size(0)

    # Validate
    head.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for feats, labels in val_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            logits = head(feats)
            val_correct += (logits.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    train_acc = train_correct / train_total
    val_acc = val_correct / val_total
    if val_acc > best_val_acc:
        best_val_acc = val_acc
    print(f"  Epoch {epoch+1:2d}/{EPOCHS}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

feature_extraction_val_acc = best_val_acc
print(f"\nFeature-extraction-only validation accuracy: {feature_extraction_val_acc:.4f} ({feature_extraction_val_acc:.2%})")

# ============================================================
# TASK 4: Fine-tune if Needed
# ============================================================
print("\n" + "=" * 70)
print("TASK 4: FINE-TUNING DECISION")
print("=" * 70)

if feature_extraction_val_acc < 0.80:
    print(f"Validation accuracy ({feature_extraction_val_acc:.2%}) < 80%.")
    print("Unfreezing backbone layer4 and continuing training at lower lr...")

    # Rebuild full model with head attached
    full_model = resnet18(weights=ResNet18_Weights.DEFAULT)
    # Freeze everything except layer4
    for name, param in full_model.named_parameters():
        if "layer4" not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    # Replace fc with our trained head
    full_model.fc = nn.Linear(512, 10)
    # Copy head weights
    full_model.fc.weight.data = head.weight.data.clone()
    full_model.fc.bias.data = head.bias.data.clone()
    full_model = full_model.to(DEVICE)

    fine_tune_lr = 1e-4
    fine_tune_epochs = 5
    ft_optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, full_model.parameters()),
        lr=fine_tune_lr
    )

    # Need actual image loaders for fine-tuning (not cached features)
    ft_train_loader = DataLoader(train_preprocessed, batch_size=64, shuffle=True, num_workers=0)
    ft_val_loader = DataLoader(val_preprocessed, batch_size=64, shuffle=False, num_workers=0)

    print(f"Fine-tuning: Adam, lr={fine_tune_lr}, epochs={fine_tune_epochs}")

    best_ft_val_acc = 0.0
    for epoch in range(fine_tune_epochs):
        full_model.train()
        correct = 0
        total = 0
        for images, labels in ft_train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            ft_optimizer.zero_grad()
            logits = full_model(images)
            loss = criterion(logits, labels)
            loss.backward()
            ft_optimizer.step()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        full_model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in ft_val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = full_model(images)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        t_acc = correct / total
        v_acc = val_correct / val_total
        if v_acc > best_ft_val_acc:
            best_ft_val_acc = v_acc
            # Save best fine-tuned model state
            best_ft_state = {k: v.clone() for k, v in full_model.state_dict().items()}
        print(f"  FT Epoch {epoch+1}/{fine_tune_epochs}: train_acc={t_acc:.4f}, val_acc={v_acc:.4f}")

    print(f"\nBefore fine-tuning (feature-extraction only): val_acc={feature_extraction_val_acc:.4f}")
    print(f"After fine-tuning (layer4 unfrozen):          val_acc={best_ft_val_acc:.4f}")
    final_model = full_model
    final_model.load_state_dict(best_ft_state)
    use_full_model = True
else:
    print(f"Validation accuracy ({feature_extraction_val_acc:.2%}) >= 80%.")
    print("Fine-tuning NOT needed. Using feature-extraction-only model.")
    print(f"Feature-extraction-only validation accuracy: {feature_extraction_val_acc:.4f}")
    use_full_model = False

# ============================================================
# TASK 5: Evaluate on Test Set
# ============================================================
print("\n" + "=" * 70)
print("TASK 5: FINAL TEST-SET EVALUATION")
print("=" * 70)

if use_full_model:
    # Evaluate with fine-tuned full model
    final_model.eval()
    test_loader_full = DataLoader(test_preprocessed, batch_size=64, shuffle=False, num_workers=0)
    all_preds = []
    all_true = []
    with torch.no_grad():
        for images, labels in test_loader_full:
            images = images.to(DEVICE)
            logits = final_model(images)
            preds = logits.argmax(1).cpu()
            all_preds.extend(preds.numpy())
            all_true.extend(labels.numpy())
else:
    # Evaluate with cached features + head
    head.eval()
    test_ds = torch.utils.data.TensorDataset(test_features, test_labels_tensor)
    test_loader_head = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    all_preds = []
    all_true = []
    with torch.no_grad():
        for feats, labels in test_loader_head:
            feats = feats.to(DEVICE)
            logits = head(feats)
            preds = logits.argmax(1).cpu()
            all_preds.extend(preds.numpy())
            all_true.extend(labels.numpy())

all_preds = np.array(all_preds)
all_true = np.array(all_true)
test_accuracy = (all_preds == all_true).mean()

print(f"\nFinal test-set accuracy: {test_accuracy:.4f} ({test_accuracy:.2%})")
if test_accuracy >= 0.80:
    print(f"[PASS] Test accuracy >= 80%")
else:
    print(f"[WARN] Test accuracy < 80% ({test_accuracy:.2%})")

# Confusion matrix
cm = confusion_matrix(all_true, all_preds)
print(f"\n10x10 Confusion Matrix:")
# Header
print(f"{'':>14s}", end="")
for i, name in enumerate(CLASS_NAMES):
    print(f"{name[:6]:>7s}", end="")
print()
for i, name in enumerate(CLASS_NAMES):
    print(f"  {name:>12s}", end="")
    for j in range(10):
        print(f"{cm[i, j]:>7d}", end="")
    print()

# Classification report
print(f"\nPer-class Precision / Recall:")
report = classification_report(all_true, all_preds, target_names=CLASS_NAMES, digits=4)
print(report)

# ============================================================
# TASK 6: Document Confusion Patterns
# ============================================================
print("=" * 70)
print("TASK 6: CONFUSION PATTERNS")
print("=" * 70)

# Find top confused pairs from confusion matrix (off-diagonal)
confused_pairs = []
for i in range(10):
    for j in range(10):
        if i != j:
            confused_pairs.append((cm[i, j] + cm[j, i], i, j, cm[i, j], cm[j, i]))

confused_pairs.sort(reverse=True)
# Deduplicate (i,j) and (j,i)
seen = set()
top_pairs = []
for total, i, j, ij, ji in confused_pairs:
    key = (min(i, j), max(i, j))
    if key not in seen:
        seen.add(key)
        top_pairs.append((total, i, j, ij, ji))
    if len(top_pairs) == 2:
        break

print(f"\nTwo most-confused category pairs (from actual confusion matrix):\n")

for rank, (total, i, j, ij, ji) in enumerate(top_pairs, 1):
    name_i, name_j = CLASS_NAMES[i], CLASS_NAMES[j]
    print(f"  Pair {rank}: {name_i} <-> {name_j}")
    print(f"    {name_i} misclassified as {name_j}: {ij}")
    print(f"    {name_j} misclassified as {name_i}: {cm[j, i]}")
    print(f"    Total bidirectional confusion: {total}")

    # Contextual explanation
    pair_set = {CLASS_NAMES[i], CLASS_NAMES[j]}
    if pair_set == {"Shirt", "T-shirt/top"} or pair_set == {"Shirt", "Coat"} or pair_set == {"Shirt", "Pullover"}:
        print(f"    Explanation: Both {name_i} and {name_j} share a similar boxy upper-body")
        print(f"    silhouette at 28x28 resolution. Without color or texture cues (grayscale),")
        print(f"    the model relies solely on shape, and the torso outlines of these garments")
        print(f"    are nearly identical — both have sleeves extending from a central body.")
    elif pair_set == {"Sneaker", "Ankle boot"}:
        print(f"    Explanation: Sneakers and ankle boots share a similar low-cut footwear")
        print(f"    silhouette. At 28x28 grayscale resolution, both appear as compact shapes")
        print(f"    with a sole and upper portion. The distinguishing features (heel height,")
        print(f"    material texture, lacing pattern) are lost at this resolution.")
    elif pair_set == {"Pullover", "Coat"}:
        print(f"    Explanation: Pullovers and coats share a long-sleeve upper-body silhouette.")
        print(f"    At low resolution, both appear as broad torso shapes with extended arms.")
        print(f"    The key difference (front opening on coats) is often invisible at 28x28.")
    elif pair_set == {"T-shirt/top", "Dress"}:
        print(f"    Explanation: T-shirts and dresses can share a similar A-line silhouette,")
        print(f"    especially short dresses. At 28x28 resolution, a loose T-shirt and a")
        print(f"    short dress may produce nearly identical outlines.")
    elif pair_set == {"Coat", "Shirt"}:
        print(f"    Explanation: Both coats and shirts are upper-body garments with similar")
        print(f"    outlines — sleeves, collar area, and torso. At 28x28 grayscale, the")
        print(f"    thickness/length differences that distinguish them are hard to discern.")
    else:
        print(f"    Explanation: These categories share visual similarities in their overall")
        print(f"    silhouette at the low 28x28 grayscale resolution of FashionMNIST. Without")
        print(f"    color, texture, or fine detail cues, the model struggles to distinguish")
        print(f"    items with similar outlines.")
    print()

# ============================================================
# TASK 7: Save Model Artifact
# ============================================================
print("=" * 70)
print("TASK 7: SAVE MODEL")
print("=" * 70)

def build_model():
    """Reconstruct the model architecture (must match training)."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 10)
    return model

if use_full_model:
    # Save full fine-tuned model
    torch.save(final_model.state_dict(), "models/product_classifier.pt")
    print("Saved fine-tuned full model: models/product_classifier.pt")
else:
    # Save backbone + head as a single model
    save_model = build_model()
    # Copy backbone weights
    backbone_full = resnet18(weights=ResNet18_Weights.DEFAULT)
    state = backbone_full.state_dict()
    # Replace fc weights with our trained head
    state["fc.weight"] = head.weight.data.cpu()
    state["fc.bias"] = head.bias.data.cpu()
    save_model.load_state_dict(state)
    torch.save(save_model.state_dict(), "models/product_classifier.pt")
    print("Saved feature-extraction model (backbone + head): models/product_classifier.pt")


def load_model(weights_path="models/product_classifier.pt"):
    """Load the trained model for inference."""
    model = build_model()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def predict_image(model, image_path):
    """Predict class for a single image file."""
    img = Image.open(image_path).convert("L")  # grayscale
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img)
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)
        pred_idx = probs.argmax().item()
    return {"label": CLASS_NAMES[pred_idx], "confidence": round(probs[0, pred_idx].item(), 4)}


# Verification
print("\n--- Verification ---")
loaded = load_model("models/product_classifier.pt")
# Quick test on first test image
test_img, test_label = test_dataset[0]
# Save temporarily to test predict_image
temp_path = "data/sample_images/_temp_verify.png"
temp_img = Image.fromarray((test_img.squeeze().numpy() * 255).astype(np.uint8), mode="L")
temp_img.save(temp_path)
result = predict_image(loaded, temp_path)
print(f"Test image true label: {CLASS_NAMES[test_label]}")
print(f"Predicted: {result}")
os.remove(temp_path)
print(f"Model loads and predicts successfully.")

# ============================================================
# TASK 8: Export Sample Images
# ============================================================
print("\n" + "=" * 70)
print("TASK 8: EXPORT SAMPLE IMAGES")
print("=" * 70)

# Pick test images covering different classes
sample_dir = "data/sample_images"
exported = []
classes_seen = set()
idx = 0
while len(exported) < 8 and idx < len(test_dataset):
    img_tensor, label = test_dataset[idx]
    if label not in classes_seen:
        classes_seen.add(label)
        class_name = CLASS_NAMES[label].lower().replace("/", "_").replace(" ", "_")
        filename = f"{len(exported)+1:02d}_{class_name}.png"
        filepath = os.path.join(sample_dir, filename)
        img_arr = (img_tensor.squeeze().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_arr, mode="L")
        pil_img.save(filepath)
        exported.append((filename, CLASS_NAMES[label]))
        print(f"  Exported: {filename} (true label: {CLASS_NAMES[label]})")
    idx += 1

# Verify predict_image works on exported files
print(f"\n--- Verification on exported images ---")
loaded = load_model("models/product_classifier.pt")
for filename, true_label in exported[:3]:
    filepath = os.path.join(sample_dir, filename)
    result = predict_image(loaded, filepath)
    match = "OK" if result["label"] == true_label else "MISMATCH"
    print(f"  {filename}: true={true_label}, pred={result['label']} ({result['confidence']:.4f}) [{match}]")

print(f"\nTotal exported: {len(exported)} images to {sample_dir}/")

print("\n" + "=" * 70)
print("PART 2 COMPLETE")
print("=" * 70)
print(f"Key results:")
print(f"  - Feature-extraction val accuracy: {feature_extraction_val_acc:.4f}")
if use_full_model:
    print(f"  - Fine-tuned val accuracy: {best_ft_val_acc:.4f}")
print(f"  - Test accuracy: {test_accuracy:.4f} ({test_accuracy:.2%})")
print(f"  - Model saved: models/product_classifier.pt")
print(f"  - Sample images: {len(exported)} files in data/sample_images/")
