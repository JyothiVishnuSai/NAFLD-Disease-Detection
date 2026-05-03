import json
import os

# Phase 4b: Refined Clinical Modeling (Standardized Workflow v4)
# Robust Python structure for notebook generation

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 4b: Refined Clinical Modeling (Binary Edition)\n",
                "**Binary Mapping:** Normal (0), NAFLD (1)\n",
                "**Standard Features:** 11 core clinical attributes."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Setup & Config\n",
                "from google.colab import drive\n",
                "import os, joblib\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler, label_binarize\n",
                "from sklearn.impute import SimpleImputer\n",
                "from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc, f1_score\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.ensemble import RandomForestClassifier\n",
                "from sklearn.svm import SVC\n",
                "from xgboost import XGBClassifier\n",
                "import tensorflow as tf\n",
                "from tensorflow.keras.models import Sequential\n",
                "from tensorflow.keras.layers import Dense, Dropout\n",
                "\n",
                "drive.mount('/content/drive')\n",
                "drive_path = '/content/drive/MyDrive/NAFLD_Project'\n",
                "dataset_clin_path = '/content/drive/MyDrive/NFLD_UltraSound_Image_&_Clinical_Dataset/Clinical data'\n",
                "CLASS_LABELS = ['Normal', 'NAFLD']\n",
                "os.makedirs(drive_path, exist_ok=True)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Part 1: Preprocessing"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. Load & Clean\n",
                "demo_df = pd.read_csv(os.path.join(dataset_clin_path, 'Demo_data.csv'))\n",
                "behsof_df = pd.read_csv(os.path.join(dataset_clin_path, 'BEHSOF_images.csv'))\n",
                "if 'Patient ID' in behsof_df.columns:\n",
                "    behsof_df['Patient ID'] = behsof_df['Patient ID'].apply(lambda x: str(x).replace('\\\\Data\\\\', '').strip() if isinstance(x, str) else x)\n",
                "df_merged = pd.merge(demo_df, behsof_df[['Patient ID']], on='Patient ID', how='inner')\n",
                "\n",
                "mapping = {'Age':'Age', 'sex':'Gender', 'BMI':'BMI', 'waist':'Waist_cm', 'ALT (SGPT)':'ALT', 'AST (SGOT)':'AST', \n",
                "           'Fasting Blood sugar':'Glucose', 'Cholestrol':'Cholesterol', 'LDL':'LDL', 'HDL':'HDL', 'Triglyceride':'Triglycerides'}\n",
                "\n",
                "df_refined = df_merged[['Patient ID', 'Fibroscan S'] + list(mapping.keys())].copy()\n",
                "df_refined.rename(columns=mapping, inplace=True)\n",
                "df_refined['Gender'] = df_refined['Gender'].map({'F': 1, 'M': 2}).fillna(1)\n",
                "\n",
                "# BINARY MAPPING: 0=Normal, 1=Disease\n",
                "df_refined['Target'] = df_refined['Fibroscan S'].apply(lambda x: 0 if x==0 else 1)\n",
                "\n",
                "X_r, y_r = df_refined.drop(columns=['Patient ID', 'Fibroscan S', 'Target']), df_refined['Target']\n",
                "imputer = SimpleImputer(strategy='median')\n",
                "X_sc = StandardScaler().fit_transform(imputer.fit_transform(X_r))\n",
                "joblib.dump(StandardScaler().fit(imputer.fit_transform(X_r)), os.path.join(drive_path, 'clinical_scaler_refined.joblib'))\n",
                "\n",
                "tr, ts = train_test_split(pd.concat([pd.DataFrame(X_sc, columns=X_r.columns), y_r.reset_index(drop=True)], axis=1), \n",
                "                          test_size=0.2, random_state=42, stratify=y_r)\n",
                "tr.to_csv(os.path.join(drive_path, 'Phase4b_Preprocessed_Train.csv'), index=False)\n",
                "ts.to_csv(os.path.join(drive_path, 'Phase4b_Preprocessed_Test.csv'), index=False)\n",
                "print(\"Data Ready.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Part 2: Training & Performance Dashboard"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Unified Training\n",
                "train_df = pd.read_csv(os.path.join(drive_path, 'Phase4b_Preprocessed_Train.csv'))\n",
                "test_df = pd.read_csv(os.path.join(drive_path, 'Phase4b_Preprocessed_Test.csv'))\n",
                "X_tr, y_tr = train_df.drop(columns=['Target']).values, train_df['Target'].values\n",
                "X_ts, y_ts = test_df.drop(columns=['Target']).values, test_df['Target'].values\n",
                "\n",
                "m_list = {\"Logistic Regression\": LogisticRegression(max_iter=1000), \"Random Forest\": RandomForestClassifier(n_estimators=100),\n",
                "          \"XGBoost\": XGBClassifier(eval_metric='mlogloss'), \"SVM\": SVC(probability=True)}\n",
                "trained = {}\n",
                "for n, m in m_list.items():\n",
                "    m.fit(X_tr, y_tr)\n",
                "    trained[n] = m\n",
                "\n",
                "# ANN\n",
                "ann = Sequential([Dense(32, activation='relu', input_dim=X_tr.shape[1]), Dense(16, activation='relu'), Dense(2, activation='softmax')])\n",
                "ann.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n",
                "ann.fit(X_tr, y_tr, epochs=60, batch_size=4, verbose=0)\n",
                "trained['ANN'] = ann\n",
                "print(\"Training Complete.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Part 3: Final Analytics & Export"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. COMPREHENSIVE RESULTS & DRIVE EXPORT\n",
                "print(\"Generating Performance Dashboard...\")\n",
                "results = []\n",
                "plt.figure(figsize=(20, 15))\n",
                "y_test_bin = label_binarize(y_ts, classes=[0, 1])\n",
                "\n",
                "for i, (name, model) in enumerate(trained.items()):\n",
                "    # Prediction Logic\n",
                "    if name == \"ANN\":\n",
                "        y_prob = model.predict(X_ts, verbose=0)\n",
                "        y_pred = np.argmax(y_prob, axis=1)\n",
                "    else:\n",
                "        y_prob = model.predict_proba(X_ts)\n",
                "        y_pred = model.predict(X_ts)\n",
                "    \n",
                "    # Metrics\n",
                "    acc = accuracy_score(y_ts, y_pred)\n",
                "    f1 = f1_score(y_ts, y_pred, average='weighted')\n",
                "    fpr_macro, tpr_macro, _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())\n",
                "    area = auc(fpr_macro, tpr_macro)\n",
                "    \n",
                "    results.append({\"Model\": name, \"Accuracy\": acc, \"F1 Score\": f1, \"ROC AUC\": area})\n",
                "    \n",
                "    # Subplot: Confusion Matrix\n",
                "    plt.subplot(3, 2, i+1)\n",
                "    cm = confusion_matrix(y_ts, y_pred)\n",
                "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)\n",
                "    plt.title(f\"{name} (Acc: {acc*100:.1f}%)\")\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.savefig(os.path.join(drive_path, 'Clinical_Model_Confusion_Matrices.png'))\n",
                "plt.show()\n",
                "\n",
                "# --- ROC Summary Plot ---\n",
                "plt.figure(figsize=(10, 7))\n",
                "for name, model in trained.items():\n",
                "    prob = model.predict(X_ts, verbose=0) if name == \"ANN\" else model.predict_proba(X_ts)\n",
                "    fpr, tpr, _ = roc_curve(y_test_bin.ravel(), prob.ravel())\n",
                "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {auc(fpr, tpr):.3f})\")\n",
                "\n",
                "plt.plot([0, 1], [0, 1], 'k--', lw=2)\n",
                "plt.title(\"Multi-Class ROC Curve Analysis\")\n",
                "plt.xlabel(\"False Positive Rate\")\n",
                "plt.ylabel(\"True Positive Rate\")\n",
                "plt.legend(loc='lower right')\n",
                "plt.savefig(os.path.join(drive_path, 'Clinical_Model_ROC_Analysis.png'))\n",
                "plt.show()\n",
                "\n",
                "# --- Save Final Scorecard ---\n",
                "score_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)\n",
                "score_df.to_csv(os.path.join(drive_path, 'Clinical_Final_Metrics.csv'), index=False)\n",
                "print(\"\\n--- FINAL PERFORMANCE SCORECARD ---\")\n",
                "display(score_df)\n",
                "\n",
                "# --- Export BEST Model Architecture ---\n",
                "best_name = score_df.iloc[0]['Model']\n",
                "target_save = os.path.join(drive_path, 'Best_Clinical_Model_Refined')\n",
                "if best_name == \"ANN\":\n",
                "    trained[best_name].save(target_save + '.keras')\n",
                "else:\n",
                "    joblib.dump(trained[best_name], target_save + '.joblib')\n",
                "\n",
                "print(f\"\\n✅ STAGE 4b COMPLETED.\")\n",
                "print(f\"-> Best Model ({best_name}) and 4 analysis assets saved to: {drive_path}\")"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('Phase4b_Clinical_Model_Refined.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print("Phase 4b Notebook generated successfully.")
