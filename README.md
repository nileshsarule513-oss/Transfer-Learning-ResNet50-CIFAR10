# 🖼️ Transfer Learning for Image Classification using ResNet50

> **Lab Assignment 2 — Deep Learning Lab (MDM)**  
> Implementation of Transfer Learning with ResNet50 on CIFAR-10 Dataset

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

This project implements **Transfer Learning** using a pre-trained **ResNet50** model (ImageNet weights) for multi-class image classification on the **CIFAR-10** dataset. The backbone is frozen and a custom classification head is trained on top.

---

## 📄 Research Paper

| Field | Details |
|---|---|
| **Title** | Transfer Learning Using Deep Convolutional Neural Networks for Image Classification |
| **Model Used** | ResNet50 |
| **Technique** | Transfer Learning + Fine-Tuning |

---

## 🗂️ Dataset

**Dataset:** CIFAR-10  
**Source:** Keras Built-in — `tf.keras.datasets.cifar10`

| Property | Details |
|---|---|
| Total Images | 60,000 |
| Classes | 10 (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck) |
| Original Size | 32×32 pixels |
| Resized To | 128×128 pixels |
| Training Subset | 10,000 images |
| Validation Split | 2,000 images |
| Test Set | 10,000 images |

**Preprocessing:** Normalized to [0,1], resized to 128×128, train/val split applied.

---

## 📁 Project Structure

```
📦 transfer-learning-resnet50-cifar10/
│
├── 📓 Lab_Assignment_2_Transfer_Learning.ipynb
├── 📄 README.md
│
└── 📊 outputs/
    ├── accuracy_plot.png
    ├── loss_plot.png
    └── confusion_matrix.png
```

---

## ⚙️ Methodology

### Architecture

```
Input (128×128×3)
        ↓
ResNet50 Backbone (ImageNet, FROZEN)
        ↓
GlobalAveragePooling2D
        ↓
Dense(128, relu)
        ↓
Dropout(0.5)
        ↓
Dense(10, softmax)
```

### Hyperparameters

| Parameter | Value |
|---|---|
| Image Size | 128×128 |
| Batch Size | 32 |
| Epochs | 5 |
| Optimizer | Adam |
| Loss | Sparse Categorical Crossentropy |
| Trainable Params | ~263,562 (head only) |
| Non-trainable Params | ~23.5M (frozen backbone) |

---

## 📊 Results

### Performance (5 Epochs, Frozen Backbone)

| Metric | Value |
|---|---|
| Test Accuracy | ~20% |
| Overall F1-Score | ~0.16 |

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| airplane | 0.21 | 0.09 | 0.13 |
| automobile | 0.32 | 0.16 | 0.21 |
| bird | 0.18 | 0.38 | 0.24 |
| cat | 0.13 | 0.09 | 0.11 |
| deer | 0.00 | 0.00 | 0.00 |
| dog | 0.00 | 0.00 | 0.00 |
| frog | 0.21 | 0.02 | 0.04 |
| horse | 0.16 | 0.75 | 0.27 |
| ship | 0.43 | 0.36 | 0.39 |
| truck | 0.28 | 0.20 | 0.24 |

### Comparison with Research Paper

| Parameter | Research Paper | Our Result |
|---|---|---|
| Accuracy | ~90–95% | ~20% |
| Epochs | High | 5 only |
| Fine-tuning | Yes | No (frozen) |
| Dataset Size | Large | 10k subset |

> **Why lower accuracy?** Only 5 epochs, fully frozen backbone, small subset (10k images), and 128×128 vs 224×224 native input size.

### Suggested Improvements
- Increase epochs to 20–50
- Unfreeze top 20–30 ResNet50 layers for fine-tuning
- Use full CIFAR-10 (50k training images)
- Resize to 224×224
- Add data augmentation
- Try EfficientNetB0 for better accuracy

---

## ▶️ How to Run

### Google Colab (Recommended)

1. Open notebook in Colab
2. Set runtime to **GPU** (T4)
3. Run all cells — CIFAR-10 downloads automatically

```python
# No manual download needed
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
```

### Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/transfer-learning-resnet50.git
cd transfer-learning-resnet50
pip install tensorflow numpy matplotlib seaborn scikit-learn
jupyter notebook Lab_Assignment_2_Transfer_Learning.ipynb
```

---

## 📦 Requirements

```
tensorflow >= 2.12
numpy
matplotlib
seaborn
scikit-learn
```

---

## ✅ Submission Checklist

| Item | Status |
|---|---|
| Research paper details | ✔ |
| Code (Python Notebook) | ✔ |
| Dataset description | ✔ |
| Confusion matrix | ✔ |
| Accuracy & Loss curves | ✔ |
| Classification report | ✔ |
| Paper comparison | ✔ |
| GitHub Repository | [Insert Link] |

---

## 👥 Team

| Name | PRN | Role |
|---|---|---|
| **Nilesh Raju Sarule** | 202301070012 | Implementation, Training, Evaluation |
| **Vedant Tarate** | 202301070134 | Research & Dataset Preparation |
| **Vaibhav Tajane** | 202301070008 | Model Building & Analysis |
| **Rohit Thorat** | 202402070041 | Evaluation & Report |

**Course:** Deep Learning Lab (MDM)  
**Institution:** MIT Academy of Engineering (MITAOE), Alandi, Pune  
**Date:** 31-03-2026

---

## 📚 References

1. He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
2. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* University of Toronto.
3. Keras Documentation: https://keras.io

---

## 🖊️ Declaration

I, **Nilesh Raju Sarule** (PRN: 202301070012), confirm that the work submitted is my own, completed following academic integrity guidelines.

**GitHub Repository Link:** [Insert GitHub Link]  
**Signature:** Nilesh Raju Sarule
