# 🩺 Hybrid Multimodal AI for NAFLD Severity Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Elite--Dashboard-blueviolet.svg)](https://streamlit.io/)
[![XAI](https://img.shields.io/badge/XAI-Grad--CAM%20%26%20SHAP-success.svg)](https://github.com/shap/shap)

## 📌 Project Overview
This project implements a sophisticated **Multimodal Hybrid AI System** for the detection of Non-Alcoholic Fatty Liver Disease (NAFLD). It utilizes a multi-stage training pipeline that independently optimizes clinical and visual branches before fusing them for a final diagnostic decision.

---

## 📁 Dataset Organization
The project is built upon three distinct data structures:
*   **Clinical Dataset**: Located in the `Clinical data` folder. Contains biochemical markers and patient biometric data.
*   **Image Dataset**: Located in the `BEHSOF` folder. Contains enhanced liver ultrasound scans (processed via the BEHSOF algorithm).
*   **Multimodal Dataset**: Located in the `NFLD_UltraSound_Image_&_Clinical_Dataset` folder. Contains perfectly aligned (paired) clinical and image data for the same patients.

---

## 🧬 Project Methodology

### Phase 1: Clinical Model Excellence
We evaluated 5 different models on the clinical dataset to find the most robust biochemical diagnostic engine.
| Model Structure | Accuracy | F1-Score | ROC AUC |
| **Logistic Regression (Clinical)** | **91.30%** | **0.9500** | **0.9333** |

### Phase 2: Image Model Excellence
We compared state-of-the-art CNN backbones (EfficientNet vs. ResNet) on the image-only dataset.
| Model Structure | Accuracy | F1-Score | ROC AUC |
| **EfficientNet-B0 (Image Only)** | **90.87%** | **0.8652** | **0.9052** |

### Phase 3: Elite Multimodal Hybrid Fusion
Using the finalized multimodal dataset, we implemented a late-fusion architecture:
1.  **Feature Extraction**: 
    *   Clinical features are distilled using the pre-trained **Logistic Regression** model.
    *   Visual features are distilled using the pre-trained **EfficientNet-B0** backbone.
2.  **Hybrid Modeling**: The extracted features are concatenated and passed into a final fusion classifier.
3.  **Winner**: After comparing **XGBoost** and **FCNN**, the **XGBoost** model was selected as the winning fusion classifier.

### Binary Classification Strategy
The system operates on a binary classification logic:
*   **0**: No NAFLD (Healthy)
*   **1**: NAFLD Detected

---

## 🔍 Explainable AI (XAI)
To ensure clinical trust, the system integrates two interpretability layers:
*   **Grad-CAM**: Generates visual heatmaps on ultrasound scans to highlight pathological textures.
*   **SHAP**: Provides a biomarker-level attribution plot, explaining which clinical values (e.g., BMI, ALT) most influenced the prediction.

---

## 🚀 Deployment
The system is deployed via an **Elite Diagnostic Hub** (`app.py`), a professional Streamlit dashboard that allows for real-time patient admission and automated diagnostic report generation.

### Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Run the hub: `streamlit run app.py`

---
*Disclaimer: This tool is a research prototype for clinical decision support. Always consult a medical professional for official diagnoses.*
