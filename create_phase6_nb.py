import json
import os

# Phase 6: Multimodal Hybrid Fusion (Standardized Update)
# Alignment:
#   Visual: EfficientNet-B0 (512-dim embeddings)
#   Clinical: Standardized 11-feature model probabilities
#   Mapping: Normal (0), Benign (1), Malignant (2)

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 6: Multimodal Hybrid Fusion (Standardized)\n",
                "**Unified Pipeline Architecture:**\n",
                "1. **Visual Branch**: Image embeddings from Best_Image_Backbone (EfficientNet-B0).\n",
                "2. **Clinical Branch**: Probability vectors from Best_Clinical_Model (Refined 11-feature branch).\n",
                "3. **Fusion Stage**: Late-fusion via Concatenation.\n",
                "4. **Hybrid Modeling**: Comparison of FCNN and XGBoost on fused multimodal data.\n",
                "\n",
                "**Standard Mapping:** [Normal=0, Benign=1, Malignant=2]"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Setup & Resource Loading\n",
                "from google.colab import drive\n",
                "import os, joblib\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score\n",
                "from sklearn.preprocessing import label_binarize\n",
                "from xgboost import XGBClassifier\n",
                "\n",
                "import tensorflow as tf\n",
                "from tensorflow.keras.models import Model, load_model, Sequential\n",
                "from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization\n",
                "\n",
                "drive.mount('/content/drive')\n",
                "drive_path = '/content/drive/MyDrive/NAFLD_Project'\n",
                "CLASS_LABELS = ['Normal', 'Benign', 'Malignant']"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Part 1: Feature Extraction & Multimodal Fusion"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Load Models and Aligned Data\n",
                "print(\"Loading multimodal resources...\")\n",
                "data = np.load(os.path.join(drive_path, 'Multimodal_Dataset_Aligned.npz'))\n",
                "X_img_raw = data['X_images']\n",
                "X_clin_raw = data['X_clinical']\n",
                "y_labels = data['y_labels']\n",
                "\n",
                "# Load Backbone & Clinical Model\n",
                "img_model = load_model(os.path.join(drive_path, 'Best_Image_Backbone_EfficientNetB0.keras'))\n",
                "clin_model_path = os.path.join(drive_path, 'Best_Clinical_Model_Refined.joblib')\n",
                "if not os.path.exists(clin_model_path):\n",
                "    clin_model_path = os.path.join(drive_path, 'Best_Clinical_Model_Refined.keras')\n",
                "\n",
                "if clin_model_path.endswith('.keras'):\n",
                "    clin_model = load_model(clin_model_path)\n",
                "else:\n",
                "    clin_model = joblib.load(clin_model_path)\n",
                "\n",
                "print(\"Stage 1: Extracting Visual Embeddings...\")\n",
                "embed_layer = next(l for l in img_model.layers if isinstance(l, tf.keras.layers.Dense) and l.units == 512)\n",
                "extractor = Model(inputs=img_model.input, outputs=embed_layer.output)\n",
                "visual_embeds = extractor.predict(X_img_raw, verbose=0)\n",
                "\n",
                "print(\"Stage 2: Extracting Clinical Probabilities...\")\n",
                "if hasattr(clin_model, 'predict_proba'):\n",
                "    clinical_probs = clin_model.predict_proba(X_clin_raw)\n",
                "else:\n",
                "    clinical_probs = clin_model.predict(X_clin_raw, verbose=0)\n",
                "\n",
                "print(\"Stage 3: Performing Multimodal Fusion...\")\n",
                "X_fused = np.concatenate([visual_embeds, clinical_probs], axis=1)\n",
                "print(f\"Fused Feature Vector Shape: {X_fused.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Part 2: Hybrid Training & Analysis"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Train Hybrid Architectures\n",
                "X_train, X_test, y_train, y_test = train_test_split(X_fused, y_labels, test_size=0.2, random_state=42, stratify=y_labels)\n",
                "num_classes = len(CLASS_LABELS)\n",
                "\n",
                "print(\"Training Hybrid FCNN...\")\n",
                "hybrid_fcnn = Sequential([\n",
                "    Input(shape=(X_train.shape[1],)),\n",
                "    Dense(256, activation='relu'),\n",
                "    BatchNormalization(),\n",
                "    Dropout(0.3),\n",
                "    Dense(128, activation='relu'),\n",
                "    Dense(num_classes, activation='softmax')\n",
                "])\n",
                "hybrid_fcnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n",
                "hybrid_fcnn.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=60, batch_size=8, verbose=0)\n",
                "\n",
                "print(\"Training Hybrid XGBoost...\")\n",
                "hybrid_xgb = XGBClassifier(eval_metric='mlogloss', n_estimators=100)\n",
                "hybrid_xgb.fit(X_train, y_train)\n",
                "\n",
                "print(\"Training Finalized.\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. COMPREHENSIVE HYBRID ANALYTICS & SAVE\n",
                "print(\"Generating Multimodal Scorecard...\")\n",
                "models = {'Hybrid FCNN': hybrid_fcnn, 'Hybrid XGBoost': hybrid_xgb}\n",
                "results = []\n",
                "y_test_bin = label_binarize(y_test, classes=[0, 1, 2])\n",
                "\n",
                "plt.figure(figsize=(15, 6))\n",
                "for i, (name, model) in enumerate(models.items()):\n",
                "    if name == 'Hybrid FCNN':\n",
                "        probs = model.predict(X_test, verbose=0)\n",
                "        preds = np.argmax(probs, axis=1)\n",
                "    else:\n",
                "        probs = model.predict_proba(X_test)\n",
                "        preds = model.predict(X_test)\n",
                "    \n",
                "    acc = accuracy_score(y_test, preds)\n",
                "    f1 = f1_score(y_test, preds, average='weighted')\n",
                "    results.append({\"Model\": name, \"Accuracy\": acc, \"F1 Score\": f1})\n",
                "    \n",
                "    plt.subplot(1, 2, i+1)\n",
                "    cm = confusion_matrix(y_test, preds)\n",
                "    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)\n",
                "    plt.title(f\"{name} CM\")\n",
                "\n",
                "plt.savefig(os.path.join(drive_path, 'Hybrid_Fusion_Confusion_Matrices.png'))\n",
                "plt.show()\n",
                "\n",
                "# ROC Plot\n",
                "plt.figure(figsize=(8, 6))\n",
                "for name, model in models.items():\n",
                "    p = model.predict(X_test, verbose=0) if name == 'Hybrid FCNN' else model.predict_proba(X_test)\n",
                "    fpr, tpr, _ = roc_curve(y_test_bin.ravel(), p.ravel())\n",
                "    plt.plot(fpr, tpr, label=f\"{name} (AUC={auc(fpr, tpr):.3f})\")\n",
                "plt.plot([0,1],[0,1],'k--')\n",
                "plt.legend()\n",
                "plt.savefig(os.path.join(drive_path, 'Hybrid_ROC_Analysis.png'))\n",
                "plt.show()\n",
                "\n",
                "final_scores = pd.DataFrame(results).sort_values('Accuracy', ascending=False)\n",
                "final_scores.to_csv(os.path.join(drive_path, 'Hybrid_Final_Metrics.csv'), index=False)\n",
                "display(final_scores)\n",
                "\n",
                "best_hybrid_name = final_scores.iloc[0]['Model']\n",
                "print(f\"BEST HYBRID: {best_hybrid_name}\")\n",
                "if best_hybrid_name == 'Hybrid FCNN':\n",
                "    hybrid_fcnn.save(os.path.join(drive_path, 'Ultimate_Hybrid_Model.keras'))\n",
                "else:\n",
                "    joblib.dump(hybrid_xgb, os.path.join(drive_path, 'Ultimate_Hybrid_Model.joblib'))\n",
                "print(\"PHASE 6 COMPLETE.\")"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}
    },
    "nbformat": 4, 
    "nbformat_minor": 4
}

with open('Phase6_Hybrid_Fusion_Model.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print("Phase 6 Notebook generated successfully.")
