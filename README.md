# ML Challenge 2025 – Smart Product Pricing Solution

**Team Name:** Decision Trio  
**Team Members:** Hardatt Mangrola, Abhinav Dixit, Aryan Dawra  
**Submission Date:** 13/10/2025  

---

## 1. Executive Summary

We developed a **multimodal regression model** that combines text, image, and numeric features to predict product prices.  
Our pipeline uses **DeBERTa-v3-base** for textual embeddings (384D), **CLIP-ViT-B/16** for image embeddings (512D), and extracted numeric features (`ounces`, `pack`, and their interaction).  
A **Mixture-of-Experts (MoE)** regressor with **adaptive attention fusion** and **dual expert heads** achieved a best **SMAPE score of 51** on the test set, showing excellent generalization.

---

## 2. Methodology Overview

### 2.1 Problem Analysis
We treated this as a **multimodal regression task**, requiring cross-modal understanding between product text, images, and numeric cues.

**Key Observations:**
- Text descriptions vary from 20 – 300+ words.  
- Price distribution is highly skewed ($0.13 – $2800), with few high-value samples.  
- **SMAPE** is more sensitive to small prices, causing the model to initially underpredict higher values.  
- Numeric information like *pack size* and *ounces* extracted from text helped anchor scale and quantity.

### 2.2 Solution Strategy
**Approach Type:** Hybrid multimodal (Single MoE Model)  
**Core Innovation:** Adaptive attention fusion and **Mixture-of-Experts** design with cross-attention and gating for low/high price specialization.

---

## 3. Model Architecture

### 3.1 Overview

**Data Flow Diagram:**

> Text (384D, DeBERTa-v3) → Text Encoder  
> Image (512D, CLIP-ViT-B/16) → Image Encoder  
> Numeric (ounces, pack, pack×ounces) → Numeric Encoder  
> ↓  
> **Attention Fusion → Mixture-of-Experts (Low/High Heads) → Gating Network → Final Price**

### 3.2 Components

**Text Encoder**
- Model: DeBERTa-v3-base embeddings → MLP (384 → 256 → 128)  
- Activation: LeakyReLU, Dropout(0.3)

**Image Encoder**
- Model: CLIP ViT-B/16 embeddings → MLP (512 → 256 → 128)  
- Activation: LeakyReLU, Dropout(0.3)

**Numeric Encoder**
- Inputs: `ounces`, `pack`, `pack×ounces`, missing indicators  
- Layers: Linear(4 → 128 → 64), BatchNorm, Dropout(0.25)

**Fusion + MoE**
- Adaptive attention assigns modality weights (text/image/numeric).  
- Two experts specialize in low-price and high-price ranges.  
- Gating network learns soft assignment between experts.  
- Value-weighted SMAPE loss stabilizes training across price ranges.

---

## 4. Model Performance

| Metric | Train | Validation | Test |
|:--|:--:|:--:|:--:|
| **SMAPE (%)** | 52 | 52 | **51** |

- No overfitting observed (train ≈ validation).  
- Adaptive modality weights converged near **Text: 0.45, Image: 0.35, Numeric: 0.20**.  
- Early stopping triggered after 62 epochs; best model from epoch 47.  
- Visual inspection shows strong alignment between predicted and actual prices except rare outliers.

---

## 5. Conclusion

Our **Mixture-of-Experts multimodal regressor** effectively fuses textual, visual, and numeric features for robust price prediction.  
Despite high variance and skewed distributions, the adaptive attention and dual-expert design maintained balanced performance across product types and price scales.  

---

## Appendix

### A. Code Artefacts
All implementation files are included:
- `main.py` – Full training pipeline  
- `main_with_pack_ounces.csv` – Dataset with engineered features  
- `val_predictions_numeric.csv` – Validation predictions  

### B. Additional Results
- Scatter plots show close alignment of predicted vs. actual prices.  
- Attention visualization confirms adaptive weighting behavior across epochs.  

---

**Final SMAPE:** 51 %  
**Model:** Mixture-of-Experts Regressor (Text + Image + Numeric)  
**Libraries:** PyTorch, Transformers, Scikit-learn, Matplotlib  
