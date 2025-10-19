"""
Train multimodal regressor with text, image, and numeric features (ounces, pack)
Handles missing values properly and uses the new main_with_pack_ounces.csv dataset
"""

import os
import time
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm
import matplotlib.pyplot as plt

# ----------------------------
# Configuration
# ----------------------------
TRAIN_CSV_PATH = "main_with_pack_ounces.csv"
MODEL_SAVE_PATH = "regressor_with_numeric.pt"
EPOCHS = 100
BATCH_SIZE = 64
LR = 2e-4
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Early stopping configuration
PATIENCE = 15
MIN_DELTA = 1e-4

# ----------------------------
# Load and prepare data
# ----------------------------
print("Loading training data...")
df = pd.read_csv(TRAIN_CSV_PATH)
print(f"Dataset shape: {df.shape}")

# ----------------------------------------------------
# Content-based filtering: drop a small fraction of low-information samples
# from the current training set (based on catalog_content word count).
# Safeguards: drop at most 10% to avoid removing too much data.
# ----------------------------------------------------
try:
    raw_train_meta = pd.read_csv("train.csv", usecols=["sample_id", "catalog_content"])  # to compute word counts
    raw_train_meta["catalog_word_count"] = (
        raw_train_meta["catalog_content"].fillna("").astype(str).str.split().str.len()
    )

    if "sample_id" in df.columns:
        df = df.merge(raw_train_meta[["sample_id", "catalog_word_count"]], on="sample_id", how="left")
        df["catalog_word_count"].fillna(0, inplace=True)

        # Define dynamic threshold: lower of 40 words or 20th percentile, to be conservative
        dynamic_thresh = max(15, min(40, int(np.percentile(df["catalog_word_count"].values, 20))))
        to_drop_mask = df["catalog_word_count"] < dynamic_thresh
        max_drop = int(0.1 * len(df))
        num_to_drop = min(int(to_drop_mask.sum()), max_drop)
        if num_to_drop > 0:
            before = len(df)
            # Drop the lowest word count rows up to the cap
            drop_idx = df.sort_values("catalog_word_count").index[:num_to_drop]
            df = df.drop(index=drop_idx).reset_index(drop=True)
            print(f"Content filter: Dropped {before - len(df)} low-information samples (threshold={dynamic_thresh} words, cap=10%).")
        else:
            print("Content filter: No samples dropped (thresholding produced empty set).")
        df.drop(columns=["catalog_word_count"], inplace=True)
    else:
        print("Warning: 'sample_id' not found; content-based filtering skipped.")
except Exception as e:
    print(f"Content-based filtering skipped due to error: {e}")

# Identify columns
text_cols = [c for c in df.columns if c.startswith("e") and not c.startswith("e_")]
img_cols = [c for c in df.columns if c.startswith("e_")]
numeric_cols = ['ounces', 'pack']

print(f"Found {len(text_cols)} text embeddings")
print(f"Found {len(img_cols)} image embeddings") 
print(f"Found {len(numeric_cols)} numeric features: {numeric_cols}")

# Extract features
X_text = df[text_cols].values  # Shape: (n_samples, 384)
X_img = df[img_cols].values    # Shape: (n_samples, 512)
X_numeric = df[numeric_cols].values  # Shape: (n_samples, 2) - may contain NaN

print(f"Text features shape: {X_text.shape}")
print(f"Image features shape: {X_img.shape}")
print(f"Numeric features shape: {X_numeric.shape}")

# Handle missing values in numeric features
print(f"Missing values in ounces: {np.isnan(X_numeric[:, 0]).sum()}")
print(f"Missing values in pack: {np.isnan(X_numeric[:, 1]).sum()}")

# ✅ Custom missing value handling
# - If "pack" is missing → set to 1
# - If "ounces" is missing → set to median of ounces
ounces_col = numeric_cols.index('ounces')
pack_col = numeric_cols.index('pack')

ounces_median = np.nanmedian(X_numeric[:, ounces_col])
print(f"Ounces median used for imputation: {ounces_median:.2f}")

for i in range(X_numeric.shape[0]):
    if np.isnan(X_numeric[i, ounces_col]):
        X_numeric[i, ounces_col] = ounces_median
    if np.isnan(X_numeric[i, pack_col]):
        X_numeric[i, pack_col] = 1.0

print(f"Missing values after imputation: ounces={np.isnan(X_numeric[:, ounces_col]).sum()}, pack={np.isnan(X_numeric[:, pack_col]).sum()}")

interaction_feature = (X_numeric[:, 0] * X_numeric[:, 1]).reshape(-1, 1)

# Final numeric features: ounces, pack, pack*ounces
X_numeric_final = np.hstack([X_numeric, interaction_feature])
print(f"Numeric features shape: {X_numeric_final.shape}")


# Strategy 2: Create indicator features for missing values
missing_indicators = np.isnan(df[numeric_cols].values).astype(float)
print(f"Missing indicators shape: {missing_indicators.shape}")

# Combine numeric features with missing indicators
X_numeric_enhanced = np.hstack([X_numeric, missing_indicators])  # Shape: (n_samples, 4)
print(f"Enhanced numeric features shape: {X_numeric_enhanced.shape}")

# Feature scaling
scaler_text = RobustScaler()
scaler_img = RobustScaler()
scaler_numeric = RobustScaler()

X_text_scaled = scaler_text.fit_transform(X_text)
X_img_scaled = scaler_img.fit_transform(X_img)
X_numeric_scaled = scaler_numeric.fit_transform(X_numeric_enhanced)

X_text_final = X_text_scaled   # 384
X_img_final = X_img_scaled     # 512

print(f"Final text features shape: {X_text_final.shape}")
print(f"Final image features shape: {X_img_final.shape}")
print(f"Final numeric features shape: {X_numeric_scaled.shape}")

price_original = df["price"].values.astype(np.float32)
y = np.log1p(price_original)
print(f"Target shape: {y.shape}")
print(f"Target (log-transformed) shape: {y.shape}")
print(f"Original Price Range: {df['price'].min():.2f} - {df['price'].max():.2f}")
print(f"Log-Transformed Range: {y.min():.2f} - {y.max():.2f}")

# Train/validation split
X_text_train, X_text_val, y_train, y_val = train_test_split(
    X_text_final, y, test_size=0.2, random_state=42
)
X_img_train, X_img_val, _, _ = train_test_split(
    X_img_final, y, test_size=0.2, random_state=42
)
X_numeric_train, X_numeric_val, _, _ = train_test_split(
    X_numeric_scaled, y, test_size=0.2, random_state=42
)

print(f"Training set size: {len(y_train)}")
print(f"Validation set size: {len(y_val)}")

# ----------------------------
# Dataset class
# ----------------------------
class NumericDataset(Dataset):
    def __init__(self, X_text, X_img, X_numeric, y, augment=False, mixup_alpha=0.2):
        """
        mixup_alpha: strength of mixup (0 = no mixup, 1 = full mixup)
        """
        self.X_text = torch.tensor(X_text, dtype=torch.float32)
        self.X_img = torch.tensor(X_img, dtype=torch.float32)
        self.X_numeric = torch.tensor(X_numeric, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.augment = augment
        self.mixup_alpha = mixup_alpha

        # For mixup: precompute a simple "similarity index" based on ounces (or pack)
        self.ounces_col = 0  # assuming first numeric column is ounces
        self.indices = np.arange(len(y))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x_text = self.X_text[idx].clone()
        x_img = self.X_img[idx].clone()
        x_numeric = self.X_numeric[idx].clone()
        y = self.y[idx].clone()

        if self.augment:
            # 1️⃣ Gaussian noise
            x_text = x_text + torch.randn_like(x_text) * 0.01
            x_img = x_img + torch.randn_like(x_img) * 0.01
            x_numeric = x_numeric + torch.randn_like(x_numeric) * 0.005

            # 2️⃣ Mixup for text embeddings with similar numeric feature
            if np.random.rand() < 0.5:  # 50% chance to apply mixup
                # Find similar sample based on numeric feature
                curr_ounce = x_numeric[self.ounces_col].item()
                sim_idx = np.argmin(np.abs(self.X_numeric[:, self.ounces_col].numpy() - curr_ounce))
                if sim_idx != idx:
                    lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
                    x_text = lam * x_text + (1 - lam) * self.X_text[sim_idx]
                    y = lam * y + (1 - lam) * self.y[sim_idx]

            # 3️⃣ Slight jitter for numeric features (ounces/pack)
            x_numeric[:2] = x_numeric[:2] * (1 + torch.randn(2) * 0.02)  # ±2% jitter

        return x_text, x_img, x_numeric, y

train_ds = NumericDataset(X_text_train, X_img_train, X_numeric_train, y_train, augment=True)
val_ds = NumericDataset(X_text_val, X_img_val, X_numeric_val, y_val, augment=False)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, pin_memory=True)

# ----------------------------
# Mixture-of-Experts Multimodal Regressor
# - Two expert heads (low/high price) with a gating network
# - Attention fusion across modalities with externally adaptive weights
# ----------------------------
class NumericRegressorMoE(nn.Module):
    def __init__(self, text_dim=384, img_dim=512, numeric_dim=3):
        super().__init__()

        # Encoders
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2)
        )

        self.img_encoder = nn.Sequential(
            nn.Linear(img_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2)
        )

        self.numeric_encoder = nn.Sequential(
            nn.Linear(numeric_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.15)
        )

        # Attention for fusion
        self.attention = nn.Sequential(
            nn.Linear(128 + 128 + 64, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
            nn.Softmax(dim=1)
        )

        # Externally adaptive modality importance (updated from validation)
        self.register_buffer("modality_importance", torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))

        # Two expert heads
        def make_head():
            return nn.Sequential(
                nn.Linear(128 + 128 + 64, 256),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(0.1),
                nn.Dropout(0.4),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(0.1),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.LeakyReLU(0.1),
                nn.Dropout(0.2),
                nn.Linear(64, 1)
            )

        self.predictor_low = make_head()
        self.predictor_high = make_head()

        # Gating network
        # Takes fused features (and optional similarity hints) -> probability of low/high
        self.gate = nn.Sequential(
            nn.Linear(128 + 128 + 64, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x_text, x_img, x_numeric, modality_mask=None, return_all=False):
        # modality_mask: optional tensor/list of length 3 with 1/0 to enable/disable [text, img, numeric]
        text_features = self.text_encoder(x_text)
        img_features = self.img_encoder(x_img)
        numeric_features = self.numeric_encoder(x_numeric)

        combined = torch.cat([text_features, img_features, numeric_features], dim=1)
        attn = self.attention(combined)

        # Inject adaptive modality importance (element-wise scale then renormalize)
        imp = self.modality_importance
        imp = imp / (imp.sum() + 1e-8)
        attn = attn * imp.unsqueeze(0)
        attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)

        if modality_mask is not None:
            # Zero out masked modalities and renormalize
            mask = torch.tensor(modality_mask, device=attn.device, dtype=attn.dtype).unsqueeze(0)
            attn = attn * mask
            attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)

        weighted_text = text_features * attn[:, 0:1]
        weighted_img = img_features * attn[:, 1:2]
        weighted_numeric = numeric_features * attn[:, 2:3]
        fused = torch.cat([weighted_text, weighted_img, weighted_numeric], dim=1)

        # Experts
        pred_low = self.predictor_low(fused).squeeze(-1)
        pred_high = self.predictor_high(fused).squeeze(-1)

        # Gate probabilities
        gate_logits = self.gate(fused)
        gate_probs = torch.softmax(gate_logits, dim=1)  # [:,0]=low, [:,1]=high

        # Mixture prediction (during training)
        mixture_pred = gate_probs[:, 0] * pred_low + gate_probs[:, 1] * pred_high

        if return_all:
            return mixture_pred, pred_low, pred_high, gate_probs, attn
        return mixture_pred

# Initialize model
model = NumericRegressorMoE(
    text_dim=X_text_final.shape[1],
    img_dim=X_img_final.shape[1],
    numeric_dim=X_numeric_scaled.shape[1]
).to(DEVICE)

print(f"Model (MoE) initialized with text_dim={X_text_final.shape[1]}, img_dim={X_img_final.shape[1]}, numeric_dim={X_numeric_scaled.shape[1]}")

# ----------------------------
# Loss function and optimizer
# ----------------------------
class SMAPELoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        num = torch.abs(y_pred - y_true)
        denom = (torch.abs(y_pred) + torch.abs(y_true)) / 2 + self.epsilon
        return torch.mean(num / denom)

class ValueWeightedSMAPELoss(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        # y_* are in log space; recover approximate price scale for weighting
        price_true = torch.expm1(y_true)
        weight = price_true / (price_true.mean() + 1e-8)
        num = torch.abs(y_pred - y_true)
        denom = (torch.abs(y_pred) + torch.abs(y_true)) / 2 + self.epsilon
        smape = num / denom
        return torch.mean(weight * smape)

smape_loss = SMAPELoss()
vw_smape_loss = ValueWeightedSMAPELoss()
lambda_vw = 0.5  # adaptive during training
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-6
)

# ----------------------------
# Training loop
# ----------------------------
train_losses, val_losses = [], []
best_val_loss = float('inf')
patience_counter = 0

print("Starting training...")

# Track adaptive pieces
modality_history = {"text": [], "img": [], "numeric": []}
lambda_vw = 0.5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    start_time = time.time()

    progress = tqdm(train_loader, total=len(train_loader),
                    desc=f"Epoch {epoch+1}/{EPOCHS}", ncols=100)

    for x_text, x_img, x_numeric, yb in progress:
        x_text, x_img, x_numeric, yb = x_text.to(DEVICE), x_img.to(DEVICE), x_numeric.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        preds, pred_low, pred_high, gate_probs, attn = model(x_text, x_img, x_numeric, return_all=True)
        # Expert consistency regularization (small)
        expert_div = torch.mean((pred_low - pred_high) ** 2)
        # Adaptive composite loss
        loss_primary = smape_loss(preds, yb)
        loss_vw = vw_smape_loss(preds, yb)
        loss = loss_primary * (1.0 - lambda_vw) + loss_vw * lambda_vw + 1e-4 * expert_div
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        progress.set_postfix({
            "train_loss": f"{loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    train_loss = total_loss / len(train_loader)
    train_losses.append(train_loss)

    # Validation
    model.eval()
    val_total = 0.0
    val_total_vw = 0.0
    all_preds, all_targets = [], []
    val_smape_by_modality = {"text": [], "img": [], "numeric": []}
    with torch.no_grad():
        for x_text, x_img, x_numeric, yb in val_loader:
            x_text, x_img, x_numeric, yb = x_text.to(DEVICE), x_img.to(DEVICE), x_numeric.to(DEVICE), yb.to(DEVICE)
            preds = model(x_text, x_img, x_numeric)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(yb.cpu().numpy())
            val_total += smape_loss(preds, yb).item()
            val_total_vw += vw_smape_loss(preds, yb).item()

            # Per-modality evaluation (mask others)
            pm_text = model(x_text, x_img, x_numeric, modality_mask=[1, 0, 0])
            pm_img = model(x_text, x_img, x_numeric, modality_mask=[0, 1, 0])
            pm_num = model(x_text, x_img, x_numeric, modality_mask=[0, 0, 1])
            val_smape_by_modality["text"].append(smape_loss(pm_text, yb).item())
            val_smape_by_modality["img"].append(smape_loss(pm_img, yb).item())
            val_smape_by_modality["numeric"].append(smape_loss(pm_num, yb).item())

    val_loss = val_total / len(val_loader)
    val_loss_vw = val_total_vw / len(val_loader)
    val_losses.append(val_loss)

    scheduler.step(val_loss)
    overfitting_gap = val_loss - train_loss
    
    # Adapt modality importance: lower SMAPE -> higher weight
    mod_means = {k: float(np.mean(v)) if len(v) > 0 else 1.0 for k, v in val_smape_by_modality.items()}
    inv = np.array([
        1.0 / (mod_means["text"] + 1e-8),
        1.0 / (mod_means["img"] + 1e-8),
        1.0 / (mod_means["numeric"] + 1e-8)
    ])
    inv = inv / (inv.sum() + 1e-8)
    with torch.no_grad():
        model.modality_importance.copy_(torch.tensor(inv, dtype=torch.float32, device=DEVICE))
    modality_history["text"].append(inv[0])
    modality_history["img"].append(inv[1])
    modality_history["numeric"].append(inv[2])

    # Adapt value-weighted component strength
    ratio = val_loss_vw / (val_loss + 1e-8)
    lambda_vw = float(np.clip(0.3 * ratio, 0.2, 0.8))

    if (epoch + 1) % 10 == 0:
        with torch.no_grad():
            sample_text, sample_img, sample_numeric, _ = next(iter(val_loader))
            sample_text, sample_img, sample_numeric = sample_text.to(DEVICE), sample_img.to(DEVICE), sample_numeric.to(DEVICE)
            _, _, _, _, attention_weights = model(sample_text[:1], sample_img[:1], sample_numeric[:1], return_all=True)
            print(f"  Attention (post-adapt) - Text: {attention_weights[0, 0]:.3f}, Image: {attention_weights[0, 1]:.3f}, Numeric: {attention_weights[0, 2]:.3f}")
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Train SMAPE: {train_loss:.4f} | Val SMAPE: {val_loss:.4f} | Val vWSMAPE: {val_loss_vw:.4f} | Gap: {overfitting_gap:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f} | Time: {time.time()-start_time:.1f}s")
    print(f"  Modality weights -> Text: {inv[0]:.2f}, Img: {inv[1]:.2f}, Numeric: {inv[2]:.2f}; lambda_vw={lambda_vw:.2f}")

    if val_loss < best_val_loss - MIN_DELTA:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_numeric_model.pt")
        print(f"New best model saved! Val SMAPE: {val_loss:.4f}")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break

    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f"checkpoint_numeric_epoch_{epoch+1}.pt")

# ----------------------------
# Load best model and save final model
# ----------------------------
if os.path.exists("best_numeric_model.pt"):
    model.load_state_dict(torch.load("best_numeric_model.pt"))
    print("Loaded best model based on validation performance")

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"Final model saved to {MODEL_SAVE_PATH}")

# ----------------------------
# Plot results
# ----------------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, len(train_losses)+1), train_losses, label="Train SMAPE")
plt.plot(range(1, len(val_losses)+1), val_losses, label="Val SMAPE")
plt.xlabel("Epoch")
plt.ylabel("SMAPE Loss")
plt.title("Training Progress")
plt.legend()

# plt.subplot(1, 2, 2)
# plt.scatter(all_targets, all_preds, alpha=0.6)
# plt.xlabel("Actual Price")
# plt.ylabel("Predicted Price")
# plt.title("Actual vs Predicted")
# plt.plot([min(all_targets), max(all_targets)], [min(all_targets), max(all_targets)], 'r--')

# Inverse transform back to original price scale
all_targets_exp = np.expm1(all_targets)
all_preds_exp = np.expm1(all_preds)

plt.subplot(1, 2, 2)
plt.scatter(all_targets_exp, all_preds_exp, alpha=0.6)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted (Original Scale)")
plt.plot([min(all_targets_exp), max(all_targets_exp)],
         [min(all_targets_exp), max(all_targets_exp)], 'r--')

plt.tight_layout()
plt.show()

# ----------------------------
# Save validation predictions
# ----------------------------
# df_val = pd.DataFrame({
#     "actual_price": all_targets,
#     "predicted_price": all_preds
# })
df_val = pd.DataFrame({
    "actual_price": np.expm1(all_targets),
    "predicted_price": np.expm1(all_preds)
})
df_val.to_csv("val_predictions_numeric.csv", index=False)
print("Validation predictions saved as val_predictions_numeric.csv")

print("\nTraining completed successfully!")
print(f"Final validation SMAPE: {val_loss:.4f}")
print(f"Best validation SMAPE: {best_val_loss:.4f}")
