import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np
import time

# ── CONFIG ──────────────────────────────────────────────────────
DATA_DIR   = "/Users/oscxr/Downloads/fyp_web/my_malaysia_food"
BATCH_SIZE = 32
EPOCHS     = 20       # more epochs for better convergence
LR_HEAD    = 1e-3     # learning rate for the new classification head
LR_FINETUNE = 5e-5    # very small LR for the unfrozen backbone layers

# ── TRANSFORMS ──────────────────────────────────────────────────
# Training: heavy augmentation to increase effective dataset size
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Validation: no augmentation — evaluate on clean images only
val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── DATASET LOADING ─────────────────────────────────────────────
print("[INFO] Loading dataset...")
full_dataset = datasets.ImageFolder(root=DATA_DIR)
classes = full_dataset.classes
print(f"Classes found: {classes}")

total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size   = total_size - train_size

# Split indices, then apply different transforms to each split
indices = list(range(total_size))
np.random.shuffle(indices)
train_indices = indices[:train_size]
val_indices   = indices[train_size:]

full_dataset_train = datasets.ImageFolder(root=DATA_DIR, transform=train_transforms)
full_dataset_val   = datasets.ImageFolder(root=DATA_DIR, transform=val_transforms)

train_dataset = Subset(full_dataset_train, train_indices)
val_dataset   = Subset(full_dataset_val,   val_indices)

print(f"[INFO] Total images : {total_size}")
print(f"[INFO] Training     : {train_size} images")
print(f"[INFO] Validation   : {val_size}   images")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── MODEL ────────────────────────────────────────────────────────
print("\n[INFO] Loading EfficientNet-B0 with Transfer Learning...")
model = models.efficientnet_b0(weights="DEFAULT")

# Freeze all backbone layers first
for param in model.features.parameters():
    param.requires_grad = False

# Replace the classifier head with one matching our number of classes
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, len(classes))

# Unfreeze the last 3 blocks of the backbone for fine-tuning
# EfficientNet-B0 has features[0..8]; we unfreeze [6], [7], [8]
for param in model.features[6:].parameters():
    param.requires_grad = True

print(f"[INFO] Fine-tuning last 3 backbone blocks + classifier head")
print(f"[INFO] Output classes: {len(classes)}")

# ── CLASS WEIGHTS ────────────────────────────────────────────────
print("\n[INFO] Computing class weights for imbalanced dataset...")
class_counts = np.zeros(len(classes))
for idx in train_indices:
    _, label = full_dataset[idx]
    class_counts[label] += 1

weights = sum(class_counts) / (len(classes) * class_counts)
class_weights = torch.FloatTensor(weights)

for i, cls in enumerate(classes):
    print(f"  {cls:<25} {int(class_counts[i]):>4} images | weight: {weights[i]:.3f}")

# ── OPTIMIZER & LOSS ─────────────────────────────────────────────
optimizer = optim.Adam([
    {'params': model.features[6:].parameters(), 'lr': LR_FINETUNE},
    {'params': model.classifier.parameters(),   'lr': LR_HEAD},
])

# Learning rate scheduler: reduce LR when validation accuracy plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3, verbose=True
)

criterion = nn.CrossEntropyLoss(weight=class_weights)

# ── TRAINING LOOP ────────────────────────────────────────────────
print("\n[INFO] Starting training...\n")
best_accuracy = 0.0
start_time = time.time()

for epoch in range(EPOCHS):
    # ── Training phase ──
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)

    # ── Validation phase ──
    model.eval()
    val_loss = 0.0
    correct  = 0
    total    = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    elapsed = time.time() - start_time
    print(f"Epoch [{epoch+1:>2}/{EPOCHS}] | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {avg_val_loss:.4f} | "
          f"Val Acc: {val_accuracy:.2f}% | "
          f"Elapsed: {elapsed/60:.1f}min")

    # Save best model
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        torch.save(model.state_dict(), "../Backend/my_fyp_model.pth")
        print(f"New Highest Saved model (accuracy: {best_accuracy:.2f}%)")

    # Adjust learning rate
    scheduler.step(val_accuracy)

print("\n[SUCCESS] Training complete!")
print("[SUCCESS] Best validation accuracy: {:.2f}%".format(best_accuracy))
print("[SUCCESS] Model saved to Backend/my_fyp_model.pth")