import json
import os

# Phase 6: Elite Multimodal Hybrid Fusion (SMOTE Upgrade)
# Objective: Maximize Accuracy and F1 Score using Fine-Tuned visual features and Oversampling.

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 6: Elite Multimodal Hybrid Fusion (SMOTE & Fine-Tuning)\n",
                "**The Elite Strategy:**\n",
                "1. **Visual Branch**: Use the `FineTuned_Image_Backbone.keras` for dataset-specific visual embeddings.\n",
                "2. **SMOTE Implementation**: Synthetically balance the classes to solve the F1-score gap.\n",
                "3. **Tuned XGBoost**: Optimized parameters for high-precision multimodal classification.\n",
                "\n",
                "**Goal:** Achieve 80-85% Accuracy and balanced F1 across all stages."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Setup & Specialized Imports\n",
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
                "# Install imblearn for SMOTE\n",
                "!pip install -U imbalanced-learn\n",
                "from imblearn.over_sampling import SMOTE\n",
                "\n",
                "import tensorflow as tf\n",
                "from tensorflow.keras.models import Model, load_model, Sequential\n",
                "from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization\n",
                "\n",
                "drive.mount('/content/drive')\n",
                "drive_path = '/content/drive/MyDrive/NAFLD_Project'\n",
                "CLASS_LABELS = ['Normal', 'NAFLD']"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Load Fine-Tuned Backbone and Data\n",
                "print(\"Loading Elite Resources...\")\n",
                "data = np.load(os.path.join(drive_path, 'Multimodal_Dataset_Aligned.npz'))\n",
                "X_img_raw = data['X_images']\n",
                "X_clin_raw = data['X_clinical']\n",
                "y_labels = data['y_labels']\n",
                "\n",
                "# Load Stable Backbone\n",
                "img_p = os.path.join(drive_path, 'FineTuned_Image_Backbone_Elite.keras')\n",
                "img_model = load_model(img_p if os.path.exists(img_p) else os.path.join(drive_path, 'FineTuned_Image_Backbone.keras'))\n",
                "clin_model = joblib.load(os.path.join(drive_path, 'Best_Clinical_Model_Refined.joblib'))\n",
                "\n",
                "print(\"Extracting Features...\")\n",
                "embed_layer = next(l for l in img_model.layers if isinstance(l, tf.keras.layers.Dense) and l.units == 512)\n",
                "extractor = Model(inputs=img_model.input, outputs=embed_layer.output)\n",
                "visual_embeds = extractor.predict(X_img_raw, verbose=0)\n",
                "clinical_probs = clin_model.predict_proba(X_clin_raw)\n",
                "\n",
                "X_fused_raw = np.concatenate([visual_embeds, clinical_probs], axis=1)\n",
                "mask = ~np.isnan(X_fused_raw).any(axis=1)\n",
                "X_fused = X_fused_raw[mask]\n",
                "y_labels = y_labels[mask]\n",
                "print(f\"Fused Elite Feature Shape: {X_fused.shape}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. SMOTE Applied to Fused Dataset\n",
                "print(\"Applying SMOTE to balance severity stages...\")\n",
                "smote = SMOTE(random_state=42)\n",
                "\n",
                "# Important: SMOTE only on training data to prevent leakage\n",
                "X_train, X_test, y_train, y_test = train_test_split(X_fused, y_labels, test_size=0.2, random_state=42, stratify=y_labels)\n",
                "\n",
                "X_train_res, y_train_res = smote.fit_resample(X_train, y_train)\n",
                "\n",
                "print(f\"Original Distribution: {np.bincount(y_train)}\")\n",
                "print(f\"Balanced Distribution (SMOTE): {np.bincount(y_train_res)}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Elite Training (Tuned XGBoost & FCNN)\n",
                "print(\"Training Elite Hybrid XGBoost...\")\n",
                "elite_xgb = XGBClassifier(\n",
                "    n_estimators=300,\n",
                "    learning_rate=0.03,\n",
                "    max_depth=5,\n",
                "    subsample=0.8,\n",
                "    colsample_bytree=0.8,\n",
                "    eval_metric='logloss'\n",
                ")\n",
                "elite_xgb.fit(X_train_res, y_train_res)\n",
                "\n",
                "print(\"Training Elite Hybrid FCNN...\")\n",
                "elite_fcnn = Sequential([\n",
                "    Input(shape=(X_train_res.shape[1],)),\n",
                "    Dense(256, activation='relu'),\n",
                "    BatchNormalization(),\n",
                "    Dropout(0.4),\n",
                "    Dense(128, activation='relu'),\n",
                "    BatchNormalization(),\n",
                "    Dropout(0.3),\n",
                "    Dense(2, activation='softmax')\n",
                "])\n",
                "elite_fcnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n",
                "elite_fcnn.fit(X_train_res, y_train_res, validation_data=(X_test, y_test), epochs=80, batch_size=16, verbose=0)\n",
                "\n",
                "print(\"Elite Hybrid Binary Training Complete.\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Results & Binary Benchmark Check\n",
                "models = {'Elite FCNN': elite_fcnn, 'Elite XGBoost': elite_xgb}\n",
                "results = []\n",
                "CLASS_LABELS = ['Normal', 'NAFLD (Disease)']\n",
                "\n",
                "plt.figure(figsize=(15, 6))\n",
                "for i, (name, model) in enumerate(models.items()):\n",
                "    if name == 'Elite FCNN':\n",
                "        probs = model.predict(X_test, verbose=0)\n",
                "        preds = np.argmax(probs, axis=1)\n",
                "    else:\n",
                "        probs = model.predict_proba(X_test)\n",
                "        preds = model.predict(X_test)\n",
                "    \n",
                "    acc = accuracy_score(y_test, preds)\n",
                "    f1 = f1_score(y_test, preds)\n",
                "    \n",
                "    results.append({\"Model\": name, \"Accuracy\": acc, \"F1 Score\": f1})\n",
                "    \n",
                "    plt.subplot(1, 2, i+1)\n",
                "    sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap='Greens', xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)\n",
                "    plt.title(f\"{name} (Acc: {acc*100:.1f}%, F1: {f1:.3f})\")\n",
                "\n",
                "plt.savefig(os.path.join(drive_path, 'Elite_Binary_Hybrid_Results.png'))\n",
                "plt.show()\n",
                "\n",
                "final_scores = pd.DataFrame(results).sort_values('Accuracy', ascending=False)\n",
                "final_scores.to_csv(os.path.join(drive_path, 'Elite_Binary_Metrics.csv'), index=False)\n",
                "display(final_scores)\n",
                "\n",
                "best_name = final_scores.iloc[0]['Model']\n",
                "print(f\"\\n🏆 WINNING BINARY MODEL: {best_name}\")\n",
                "\n",
                "if best_name == 'Elite FCNN':\n",
                "    elite_fcnn.save(os.path.join(drive_path, 'Ultimate_Binary_Hybrid.keras'))\n",
                "else:\n",
                "    joblib.dump(elite_xgb, os.path.join(drive_path, 'Ultimate_Binary_Hybrid.joblib'))\n",
                "\n",
                "print(\"PHASE 6 BINARY ELITE COMPLETE.\")"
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

with open('Phase6_Elite_Hybrid_Fusion.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print("Phase 6 Elite Hybrid Notebook generated.")
