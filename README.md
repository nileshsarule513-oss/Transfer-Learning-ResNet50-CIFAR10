# 🫁 Transfer Learning for Pneumonia Detection from Chest X-Rays

> **Lab Assignment 2 — Embedded Edge AI**  
> Implementation of: *"Deep Transfer Learning Using Real-World Image Features for Medical Image Classification"*  
> Gu, C. & Lee, M. (2024) — Bioengineering (Basel) | [DOI: 10.3390/bioengineering11040406](https://doi.org/10.3390/bioengineering11040406)

---

## 📋 Table of Contents
- [Overview](#overview)
- [Research Paper](#research-paper)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Team](#team)

---

## 🔍 Overview

This project implements **Real-World Feature Transfer Learning (RWFTL)** for binary classification of chest X-ray images into **Normal** vs **Pneumonia** categories. The core idea from the paper is that backbone CNNs pretrained on general-purpose ImageNet data — not medical-specific datasets — can outperform domain-specific transfer learning for medical image classification.

**Key contribution reproduced:** Grayscale chest X-ray images are converted to **RGB (3-channel)** format so that ImageNet-pretrained weights (ResNet50) can be applied directly without architectural changes.

---

## 📄 Research Paper

| Field | Details |
|---|---|
| **Title** | Deep Transfer Learning Using Real-World Image Features for Medical Image Classification, with a Case Study on Pneumonia X-ray Images |
| **Authors** | Chanhoe Gu, Minhyeok Lee |
| **Journal** | Bioengineering (Basel), 2024, 11(4), 406 |
| **DOI** | [10.3390/bioengineering11040406](https://doi.org/10.3390/bioengineering11040406) |
| **PMC Link** | [PMC11048359](https://pmc.ncbi.nlm.nih.gov/articles/PMC11048359/) |
| **Access** | Open Access (CC BY 4.0) |

### Paper Summary

Traditional transfer learning for medical imaging relies on domain-specific pretrained models trained on medical datasets, which are expensive to obtain and limited in availability. This paper proposes **RWFTL** — leveraging freely available ImageNet-pretrained models as feature extractors for medical image tasks. Experiments show RWFTL consistently outperforms:
- Training from scratch (~84% accuracy)
- Domain-specific transfer learning (~91–92% accuracy)

achieving **~96–97% accuracy** using ResNet50 and DenseNet121 on pneumonia detection.

---

## 🗂️ Dataset

**Chest X-Ray Images (Pneumonia)**  
Source: [Kaggle — paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)  
Original Paper: Kermany, D.S. et al. (2018). *Cell*, 172(5), 1122–1131.

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| Train | 1,341 | 3,875 | 5,216 |
| Val | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |

- Images are grayscale JPEG chest X-rays
- **Preprocessing:** Resized to 224×224, normalized to [0, 1], grayscale → RGB conversion
- **Augmentation (train only):** rotation ±15°, width/height shift 10%, zoom 10%, horizontal flip

---

## 📁 Project Structure

```
📦 transfer-learning-pneumonia/
│
├── 📓 Lab_Assignment_2_Transfer_Learning_Pneumonia.ipynb   # Main notebook
├── 📄 README.md                                            # This file
│
├── 📊 outputs/                    # Generated after running the notebook
│   ├── training_curves.png        # Accuracy, Loss, AUC, Recall curves
│   ├── confusion_matrix.png       # Count + Normalized confusion matrix
│   ├── per_class_metrics.png      # Per-class Precision, Recall, F1
│   ├── roc_pr_curves.png          # ROC curve and Precision-Recall curve
│   ├── comparison_chart.png       # Bar chart vs paper results
│   └── gradcam_xray.png           # Grad-CAM attention maps
│
├── 🤖 models/                     # Saved model checkpoints
│   ├── best_phase1.h5             # Best model after Phase 1
│   └── best_phase2.h5             # Best model after Phase 2 (final)
│
└── 📂 chest_xray/                 # Dataset directory (downloaded separately)
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    └── test/
```

---

## ⚙️ Methodology

The implementation follows a **two-phase transfer learning** approach:

### Architecture

```
Input (224×224×3 RGB X-ray)
        ↓
ResNet50 Backbone (ImageNet pretrained)
  └── 48 Residual Blocks
        ↓
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dense(512, relu) + L2 Regularization
        ↓
Dropout(0.5)
        ↓
Dense(128, relu) + L2 Regularization
        ↓
Dropout(0.3)
        ↓
Dense(1, sigmoid) → Binary Output
```

### Training Strategy

| Phase | Backbone | Layers Trained | Learning Rate | Optimizer |
|---|---|---|---|---|
| **Phase 1** | Frozen | Head only | 1e-3 | Adam |
| **Phase 2** | Top 40 layers unfrozen | Top backbone + Head | 1e-5 | Adam |

**Callbacks:** EarlyStopping (patience=7, monitor=val_auc), ReduceLROnPlateau, ModelCheckpoint

**Class Imbalance:** Handled via computed `class_weight` — Pneumonia:Normal ≈ 2.7:1 in training set.

---

## 📊 Results

### Performance Comparison with Paper

| Method | Accuracy | AUC | F1-Score |
|---|---|---|---|
| ResNet50 — From Scratch | 84.1% | 87.9% | 82.3% |
| DenseNet121 — From Scratch | 85.6% | 89.4% | 84.1% |
| ResNet50 — Domain TL | 91.2% | 94.1% | 90.5% |
| DenseNet121 — Domain TL | 92.4% | 95.8% | 91.7% |
| ResNet50 — Paper (RWFTL) | 96.3% | 97.9% | 96.1% |
| DenseNet121 — Paper (RWFTL) | **97.1%** | **98.5%** | **96.9%** |
| **ResNet50 — Ours (RWFTL)** | *see notebook output* | *see notebook output* | *see notebook output* |

> RWFTL = Real-World Feature Transfer Learning (ImageNet backbone applied to medical X-rays)

### Visualizations Produced
- ✅ Training/Validation curves (Accuracy, Loss, AUC, Recall)
- ✅ Confusion Matrix (counts + normalized)
- ✅ ROC Curve with AUC score
- ✅ Precision-Recall Curve
- ✅ Per-class Precision, Recall, F1 bar charts
- ✅ Feature maps from 3 ResNet50 layers (conv1, conv2_block3, conv4_block6)
- ✅ Grad-CAM activation overlays on test X-rays

---

## ▶️ How to Run

### Option 1: Google Colab (Recommended)

1. Open the notebook in Colab:  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)

3. Upload your `kaggle.json` API token via the Files panel

4. Run cells top to bottom — the notebook will:
   - Install dependencies
   - Download the dataset from Kaggle
   - Train Phase 1 (head only, ~10 epochs)
   - Train Phase 2 (fine-tuning, ~20 epochs)
   - Generate all plots and save checkpoints

### Option 2: Local Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/transfer-learning-pneumonia.git
cd transfer-learning-pneumonia

# Install dependencies
pip install tensorflow matplotlib seaborn scikit-learn kaggle

# Download dataset
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d chest_xray/

# Run notebook
jupyter notebook Lab_Assignment_2_Transfer_Learning_Pneumonia.ipynb
```

---

## 📦 Requirements

```
tensorflow >= 2.12
numpy
matplotlib
seaborn
scikit-learn
kaggle
```

Install all at once:
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn kaggle
```

**Hardware:** GPU recommended (Google Colab T4 is sufficient). CPU-only training will be very slow (~3–5× longer).

---

## 👥 Team

| Name | PRN | Role |
|---|---|---|
| **Nilesh Raju Sarule** | 202301070012 | Implementation, Training, Evaluation |
| **Vedant Tarate** | 202301070134 | [Role] |
| **Vaibhav Tajane** | 202301070008 | [Role] |
| **Rohit Thorat** | 202402070041 | [Role] |

**Course:** Embedded Edge AI  
**Institution:** MIT Academy of Engineering (MITAOE), Alandi, Pune  
**Guide:** [Professor Name]  
**Submission Date:** April 2025

---

## 📚 References

1. Gu, C. & Lee, M. (2024). *Deep Transfer Learning Using Real-World Image Features for Medical Image Classification.* Bioengineering (Basel), 11(4), 406. https://doi.org/10.3390/bioengineering11040406

2. Kermany, D.S. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 172(5), 1122–1131.

3. He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.

4. Selvaraju, R.R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

---

## 📜 License

This project is submitted for academic purposes under MIT Academy of Engineering guidelines.  
The Chest X-Ray dataset is used under its original license (CC BY 4.0, Kermany et al. 2018).  
The reference paper (Gu & Lee, 2024) is open access under CC BY 4.0.

---

> *"Real-world feature transfer learning demonstrates that general-purpose ImageNet-pretrained models can reliably generalize to medical image tasks, overcoming the accessibility limitations of domain-specific pretrained models."*  
> — Gu & Lee, 2024
