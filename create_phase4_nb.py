import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Phase 4: Clinical Model Generation (Baseline Modeling)\n",
        "**Upgrades incorporated in this version:**\n",
        "- **Single File 80/20 Split**: Splitting exclusively from the Preprocessed Train CSV into 80% Train and 20% Validation/Test.\n",
        "- **Rich Evaluation**: Average Accuracy, F1 Score, and ROC AUC generated for each model.\n",
        "\n",
        "**Objectives:**\n",
        "1. Train distinct models (LogReg, RandomForest, XGBoost, SVM, and ANN).\n",
        "2. Evaluate extensive metrics across the splits.\n",
        "3. Identify and save the highest performing model.\n",
        "4. Extract high-level probability semantics."
      ]
    }
  ],
  "metadata": {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"}
  },
  "nbformat": 4,
  "nbformat_minor": 0
}

code_cells = [
"""# 1. Mount Google Drive and Imports
from google.colab import drive
import os
import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score
from sklearn.preprocessing import label_binarize
from itertools import cycle

# Mount Drive
drive.mount('/content/drive')
drive_path = '/content/drive/MyDrive/NAFLD_Project'

print(f"Working Directory set to: {drive_path}")""",

"""# 2. Extracting from Preprocessed_Train.csv only (80/20 Train/Validation Split)
train_path = os.path.join(drive_path, 'Preprocessed_Train.csv')

if not os.path.exists(train_path):
    print("WARNING: Preprocessed_Train.csv not found!")
else:
    full_df = pd.read_csv(train_path)
    
    # 80/20 split
    train_df, val_df = train_test_split(full_df, test_size=0.20, random_state=42, stratify=full_df['Target'])
    
    # Target formulation
    y_train = train_df['Target'].values
    y_eval = val_df['Target'].values
    y_test = val_df['Target'].values
    
    X_train = train_df.drop(columns=['Target']).values
    X_eval = val_df.drop(columns=['Target']).values
    X_test = val_df.drop(columns=['Target']).values
    
    num_classes = len(np.unique(y_train))
    
    print(f"Total Dataset Splits Established (Only from Train Set):")
    print(f"-> Training Set (80%): {X_train.shape[0]} samples")
    print(f"-> Validation/Test Set (20%): {X_test.shape[0]} samples")
    print(f"Detected Classes for Classification: {num_classes}")""",

"""# 3. Model Initializations
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
    "SVM": SVC(probability=True, random_state=42)
}

results_test = {}
f1_test = {}
auc_test = {}
trained_models = {}

print("Standard ML Models initialized successfully.")""",

"""# 4. Standard Model Training & Metric Evaluation
print("Starting Model Training Suite...\\n")

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Inference
    y_pred_test = model.predict(X_test)
    y_score = model.predict_proba(X_test)
    
    # Extract robust metrics
    acc_test = accuracy_score(y_test, y_pred_test)
    f1 = f1_score(y_test, y_pred_test, average='weighted')
    
    # Calculate continuous Micro-ROC AUC
    y_test_bin = label_binarize(y_test, classes=np.unique(y_train))
    if y_test_bin.shape[1] == 1:
        y_test_bin = np.hstack((1 - y_test_bin, y_test_bin))
        if y_score.shape[1] == 1:
            y_score = np.hstack((1 - y_score, y_score))
            
    try:
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc = auc(fpr, tpr)
    except:
        roc_auc = 0.0
        
    results_test[name] = acc_test
    f1_test[name] = f1
    auc_test[name] = roc_auc
    
    print(f"--- {name} ---")
    print(f"Test Accuracy: {acc_test*100:.2f}% | F1 Score: {f1:.4f} | ROC AUC: {roc_auc:.4f}")""",

"""# 5. ANN Training
print("\\n--- Artificial Neural Network ---")
ann_model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(num_classes, activation='softmax')
])

ann_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

# Training without strict epoch limits 
history = ann_model.fit(
    X_train, y_train,
    validation_data=(X_eval, y_eval),  
    epochs=500,
    batch_size=8,
    callbacks=[early_stop],
    verbose=0 
)

# Inference and Metrics
y_score_ann = ann_model.predict(X_test, verbose=0)
y_pred_ann = np.argmax(y_score_ann, axis=1)

ann_acc = accuracy_score(y_test, y_pred_ann)
f1_ann = f1_score(y_test, y_pred_ann, average='weighted')

if y_score_ann.shape[1] == 1: 
    y_score_ann = np.hstack((1 - y_score_ann, y_score_ann))
y_test_bin_ann = label_binarize(y_test, classes=np.unique(y_train))
if y_test_bin_ann.shape[1] == 1:
    y_test_bin_ann = np.hstack((1 - y_test_bin_ann, y_test_bin_ann))
fpr_ann, tpr_ann, _ = roc_curve(y_test_bin_ann.ravel(), y_score_ann.ravel())
roc_auc_ann = auc(fpr_ann, tpr_ann)

results_test["ANN"] = ann_acc
f1_test["ANN"] = f1_ann
auc_test["ANN"] = roc_auc_ann

print(f"ANN Test Accuracy: {ann_acc*100:.2f}% | F1 Score: {f1_ann:.4f} | ROC AUC: {roc_auc_ann:.4f}")""",

"""# 6. Model Performance Comparison (Scorecard & Bar Chart)
comparison_df = pd.DataFrame({
    'Model': list(results_test.keys()),
    'Accuracy': [results_test[m] for m in results_test.keys()],
    'F1 Score': [f1_test[m] for m in results_test.keys()],
    'ROC AUC': [auc_test[m] for m in results_test.keys()]
})

print("--- Final Model Performance Scorecard ---")
display(comparison_df.sort_values(by='Accuracy', ascending=False).style.background_gradient(cmap='Blues'))

# Plotting the comparison
plt.figure(figsize=(12, 6))
bar_width = 0.25
index = np.arange(len(comparison_df['Model']))

plt.bar(index, comparison_df['Accuracy'], bar_width, label='Test Accuracy', color='skyblue')
plt.bar(index + bar_width, comparison_df['F1 Score'], bar_width, label='F1 Score', color='salmon')
plt.bar(index + 2*bar_width, comparison_df['ROC AUC'], bar_width, label='ROC AUC', color='lightgreen')

plt.xlabel('Models', fontsize=12)
plt.ylabel('Score Context', fontsize=12)
plt.title('Performance Metrics Validation Across 5 Different Models', fontsize=14)
plt.xticks(index + bar_width, comparison_df['Model'], rotation=45)
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()""",

"""# 7. Evaluation and Model Selection

best_model_name = max(results_test, key=results_test.get)
print(f"🏆 BEST PERFORMING MODEL on Unknown 10% Test Data: {best_model_name} with Accuracy: {results_test[best_model_name]*100:.2f}%")""",

"""# 8. Confusion Matrices (On Test Set)
plt.figure(figsize=(18, 10))

# Standard Models
for idx, (name, model) in enumerate(trained_models.items()):
    plt.subplot(2, 3, idx + 1)
    cm = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f"{name} Confusion Matrix")

# ANN
plt.subplot(2, 3, len(trained_models) + 1)
y_pred_ann = np.argmax(ann_model.predict(X_test, verbose=0), axis=1)
cm_ann = confusion_matrix(y_test, y_pred_ann)
sns.heatmap(cm_ann, annot=True, fmt='d', cmap='Oranges', cbar=False)
plt.title("ANN Confusion Matrix")

plt.tight_layout()
plt.show()""",

"""# 9. ROC Curves representation (On Test Set)
plt.figure(figsize=(12, 10))
colors = cycle(['blue', 'red', 'green', 'orange', 'purple'])

# Plot standard models
for (name, model), color in zip(trained_models.items(), colors):
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
        if y_score.shape[1] == 1: 
            y_score = np.hstack((1 - y_score, y_score))
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (Micro-Average AUC = {roc_auc:0.4f})')

# Plot ANN
fpr, tpr, _ = roc_curve(y_test_bin_ann.ravel(), y_score_ann.ravel())
plt.plot(fpr, tpr, color='black', lw=3, linestyle=':', label=f'ANN (Micro-Average AUC = {auc_test["ANN"]:0.4f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Phase 4: Multi-Class ROC Comparison (Test Set)')
plt.legend(loc="lower right")
plt.show()""",

"""# 10. Save Best Model to Drive
if best_model_name == "ANN":
    model_save_path = os.path.join(drive_path, f"Best_Clinical_Model_ANN.keras")
    ann_model.save(model_save_path)
else:
    model_save_path = os.path.join(drive_path, f"Best_Clinical_Model_{best_model_name.replace(' ', '_')}.joblib")
    joblib.dump(trained_models[best_model_name], model_save_path)

print(f"✅ Successfully saved the ultimate {best_model_name} model to {model_save_path}")""",

"""# 11. Probability Export (Foundation for Phase 6 Hybrid Fusion)
# Generate probability arrays [P(Normal), P(Mild), P(Moderate), P(Severe)] 

prob_columns = [f"Prob_Class_{i}" for i in range(num_classes)]

def save_probabilities(X_data, y_true, split_name):
    if best_model_name == "ANN":
        probs = ann_model.predict(X_data, verbose=0)
    else:
        probs = trained_models[best_model_name].predict_proba(X_data)
        
    probs_df = pd.DataFrame(probs, columns=prob_columns)
    probs_df['True_Label'] = y_true
    
    file_path = os.path.join(drive_path, f"Clinical_{split_name}_Probabilities.csv")
    probs_df.to_csv(file_path, index=False)
    print(f"-> {split_name} Probs Saved To: {file_path}")
    return probs_df

print("Exporting Phase 4 Probability Feature Vectors...")
save_probabilities(X_train, y_train, "Train")
save_probabilities(X_eval, y_eval, "Eval")
test_df_save = save_probabilities(X_test, y_test, "Test")

print("\\n✅ All Probability Vectors Successfully Exported for Hybrid AI Fusion!")
display(test_df_save.head())"""
]

# Generate cells
for code in code_cells:
    lines = [line + "\n" for line in code.split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")

    notebook["cells"].append({
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": lines
    })

# Write to .ipynb file
with open('Phase4_Clinical_Model_Training.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Phase 4 Notebook generated successfully with new split logic and full evaluation metrics.")
