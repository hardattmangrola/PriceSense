"""
Test the trained numeric regressor on test data
Handles missing values and uses the same preprocessing as training
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings('ignore')

# ----------------------------
# Configuration
# ----------------------------
TEST_CSV_PATH = "main_with_pack_ounces_test.csv"  # Test data CSV
TRAIN_CSV_PATH = "main_with_pack_ounces.csv"  # For fitting scalers
MODEL_PATH = "regressor_with_numeric.pt"
FINAL_OUTPUT_PATH = "final_numeric_predictions.csv"
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ----------------------------
# Model definition (matches training MoE)
# ----------------------------
class NumericRegressorMoE(nn.Module):
    def __init__(self, text_dim=384, img_dim=512, numeric_dim=4):
        super().__init__()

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

        self.attention = nn.Sequential(
            nn.Linear(128 + 128 + 64, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
            nn.Softmax(dim=1)
        )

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
        self.gate = nn.Sequential(
            nn.Linear(128 + 128 + 64, 64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 2)
        )

        # Use equal modality importance at inference (training adapted it internally)
        self.register_buffer("modality_importance", torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32))

    def forward(self, x_text, x_img, x_numeric):
        text_features = self.text_encoder(x_text)
        img_features = self.img_encoder(x_img)
        numeric_features = self.numeric_encoder(x_numeric)

        combined = torch.cat([text_features, img_features, numeric_features], dim=1)
        attn = self.attention(combined)

        imp = self.modality_importance
        imp = imp / (imp.sum() + 1e-8)
        attn = attn * imp.unsqueeze(0)
        attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)

        weighted_text = text_features * attn[:, 0:1]
        weighted_img = img_features * attn[:, 1:2]
        weighted_numeric = numeric_features * attn[:, 2:3]
        fused = torch.cat([weighted_text, weighted_img, weighted_numeric], dim=1)

        pred_low = self.predictor_low(fused).squeeze(-1)
        pred_high = self.predictor_high(fused).squeeze(-1)
        gate_probs = torch.softmax(self.gate(fused), dim=1)
        mixture = gate_probs[:, 0] * pred_low + gate_probs[:, 1] * pred_high
        return mixture

# ----------------------------
# Dataset class
# ----------------------------
class TestDataset(Dataset):
    def __init__(self, X_text, X_img, X_numeric):
        self.X_text = torch.tensor(X_text, dtype=torch.float32)
        self.X_img = torch.tensor(X_img, dtype=torch.float32)
        self.X_numeric = torch.tensor(X_numeric, dtype=torch.float32)

    def __len__(self):
        return len(self.X_text)

    def __getitem__(self, idx):
        return self.X_text[idx], self.X_img[idx], self.X_numeric[idx]

# ----------------------------
# Preprocessing function
# ----------------------------
def preprocess_features(df, scaler_text=None, scaler_img=None, scaler_numeric=None, fit_transform=True, ounces_median=None):
    # Identify embeddings (exact original dimensions)
    text_cols = [c for c in df.columns if c.startswith("e") and not c.startswith("e_")]
    img_cols = [c for c in df.columns if c.startswith("e_")]
    
    X_text = df[text_cols].values
    X_img = df[img_cols].values

    # Numeric features (must match training: ounces, pack, missing_ounces, missing_pack)
    X_num_raw = df[['ounces','pack']].values.astype(float)
    missing_indicators = np.isnan(X_num_raw).astype(float)
    if fit_transform:
        # Compute median from training and impute
        ounces_median_local = np.nanmedian(X_num_raw[:,0]) if np.any(np.isnan(X_num_raw[:,0])) else np.median(X_num_raw[:,0])
        X_num_raw[:,0] = np.where(np.isnan(X_num_raw[:,0]), ounces_median_local, X_num_raw[:,0])
        X_num_raw[:,1] = np.where(np.isnan(X_num_raw[:,1]), 1.0, X_num_raw[:,1])
    else:
        # Use training median for ounces; pack defaults to 1 when missing
        if ounces_median is None:
            raise ValueError("ounces_median must be provided when fit_transform=False")
        X_num_raw[:,0] = np.where(np.isnan(X_num_raw[:,0]), ounces_median, X_num_raw[:,0])
        X_num_raw[:,1] = np.where(np.isnan(X_num_raw[:,1]), 1.0, X_num_raw[:,1])
    X_numeric_final = np.hstack([X_num_raw, missing_indicators])  # shape: (n, 4)

    if fit_transform:
        scaler_text = RobustScaler()
        scaler_img = RobustScaler()
        scaler_numeric = RobustScaler()
        X_text_scaled = scaler_text.fit_transform(X_text)
        X_img_scaled = scaler_img.fit_transform(X_img)
        X_numeric_scaled = scaler_numeric.fit_transform(X_numeric_final)
        return X_text_scaled, X_img_scaled, X_numeric_scaled, scaler_text, scaler_img, scaler_numeric, (ounces_median_local)
    else:
        X_text_scaled = scaler_text.transform(X_text)
        X_img_scaled = scaler_img.transform(X_img)
        X_numeric_scaled = scaler_numeric.transform(X_numeric_final)
        return X_text_scaled, X_img_scaled, X_numeric_scaled

# ----------------------------
# Load data and scalers
# ----------------------------
print("Loading test data...")
df_test = pd.read_csv(TEST_CSV_PATH)

print("Loading training data for scaler fitting...")
df_train = pd.read_csv(TRAIN_CSV_PATH)

X_text_train, X_img_train, X_numeric_train, scaler_text, scaler_img, scaler_numeric, ounces_median = preprocess_features(df_train, fit_transform=True)
X_text_test, X_img_test, X_numeric_test = preprocess_features(
    df_test,
    scaler_text=scaler_text,
    scaler_img=scaler_img,
    scaler_numeric=scaler_numeric,
    fit_transform=False,
    ounces_median=ounces_median
)

# ----------------------------
# Load model
# ----------------------------
model = NumericRegressorMoE(
    text_dim=X_text_test.shape[1],
    img_dim=X_img_test.shape[1],
    numeric_dim=X_numeric_test.shape[1]
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model loaded successfully!")

# ----------------------------
# DataLoader
# ----------------------------
test_dataset = TestDataset(X_text_test, X_img_test, X_numeric_test)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ----------------------------
# Generate predictions
# ----------------------------
all_predictions = []

with torch.no_grad():
    for x_text, x_img, x_numeric in test_loader:
        x_text, x_img, x_numeric = x_text.to(DEVICE), x_img.to(DEVICE), x_numeric.to(DEVICE)
        preds = model(x_text, x_img, x_numeric)
        all_predictions.extend(preds.cpu().numpy())

# Convert back from log
all_predictions_exp = np.expm1(all_predictions)

# ----------------------------
# Save predictions
# ----------------------------
df_out = pd.DataFrame({
    'sample_id': df_test['sample_id'],
    'price': all_predictions_exp
})

df_out.to_csv(FINAL_OUTPUT_PATH, index=False)
print(f"Predictions saved to {FINAL_OUTPUT_PATH}")
print(df_out.head(10))