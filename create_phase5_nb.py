import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Phase 5: Deep Image Feature Extraction (Low RAM Version)\n",
        "**RAM Optimizations:**\n",
        "- **Explicit Deletion**: Deleting the full dataset after split to free 50% RAM.\n",
        "- **Micro-Batching**: Using batch_size=4 to prevent runtime crashes.\n",
        "- **Session Flushing**: Clearing TensorFlow backend before every model run."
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
import gc

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score
from sklearn.preprocessing import label_binarize
from itertools import cycle

import tensorflow as tf
from tensorflow.keras.applications import ResNet50, EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# Mount Drive
drive.mount('/content/drive')
drive_path = '/content/drive/MyDrive/NAFLD_Project'

print(f"Working Directory set to: {drive_path}")""",

"""# 2. Extracting from BEHSOF_preprocessed_images.npz (80/20 Train/Validation Split)
npz_path = os.path.join(drive_path, 'BEHSOF_preprocessed_images.npz')

if not os.path.exists(npz_path):
    npz_path = os.path.join(drive_path, 'BEHSOF_Preprocessed_Images.npz')

if not os.path.exists(npz_path):
    print(f"WARNING: Image Data not found at {npz_path}!")
else:
    # 1. Load Archives
    data = np.load(npz_path)
    X_full = data['images']
    y_full = data['labels']
    
    # 2. Split into 80/20
    X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.20, random_state=42, stratify=y_full)
    
    # 3. CRITICAL: Delete original full arrays from memory
    del X_full
    del y_full
    del data
    gc.collect()
    
    num_classes = len(np.unique(y_train))
    input_shape = X_train.shape[1:]
    
    print(f"Total Deep Learning Image Splits Established (Original matrices deleted to save RAM):")
    print(f"-> Training Set (80%): {X_train.shape[0]} samples")
    print(f"-> Validation Set (20%): {X_val.shape[0]} samples")
    print(f"Detected Target Classes: {num_classes}")""",

"""# 3. Model Backbones Design (ResNet-50 & EfficientNet-B0)
def build_transfer_model(base_model_func, model_name, input_shape, num_classes):
    # Set weights=None and then load manually if imagenet download is failing, or use 'imagenet'
    base_model = base_model_func(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False 
    
    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    
    latent_512 = Dense(512, activation='relu', name='latent_512')(x)
    x = Dropout(0.3)(latent_512)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, outputs, name=model_name)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

print("Image Backbones architecture defined.")""",

"""# 4. Engine Training: EfficientNet-B0
print("Starting Image Backbone Training Suite...\\n")

results_val = {}
f1_val = {}
auc_val = {}
models = {}

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

# Clear session before starting
tf.keras.backend.clear_session()
gc.collect()

print("Training EfficientNet-B0 Backbone (Micro-Batching Mode)...")
efficient_model = build_transfer_model(EfficientNetB0, "EfficientNetB0_Engine", input_shape, num_classes)
history = efficient_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=4, # Reduced to 4 for absolute stability
    callbacks=[early_stop],
    verbose=1 
)
models["EfficientNet-B0"] = efficient_model

# Inference
y_score_eff = efficient_model.predict(X_val, verbose=0, batch_size=4)
y_pred_eff = np.argmax(y_score_eff, axis=1)

results_val["EfficientNet-B0"] = accuracy_score(y_val, y_pred_eff)
f1_val["EfficientNet-B0"] = f1_score(y_val, y_pred_eff, average='weighted')

y_val_bin_e = label_binarize(y_val, classes=np.unique(y_train))
if y_val_bin_e.shape[1] == 1: y_val_bin_e = np.hstack((1 - y_val_bin_e, y_val_bin_e))
y_score_eff_bin = y_score_eff if y_score_eff.shape[1] > 1 else np.hstack((1 - y_score_eff, y_score_eff))
fpr_e, tpr_e, _ = roc_curve(y_val_bin_e.ravel(), y_score_eff_bin.ravel())
auc_val["EfficientNet-B0"] = auc(fpr_e, tpr_e)

print(f"✅ EfficientNet-B0 Complete. Acc: {results_val['EfficientNet-B0']*100:.2f}%")""",

"""# 5. Load and Evaluate Pre-trained ResNet-50
resnet_path = os.path.join(drive_path, "Best_Image_Backbone_ResNet50.keras")

if os.path.exists(resnet_path):
    print(f"Loading already trained ResNet-50 from {resnet_path}...")
    # Flush EfficientNet out of RAM before loading ResNet
    tf.keras.backend.clear_session()
    gc.collect()
    
    resnet_model = tf.keras.models.load_model(resnet_path)
    models["ResNet-50"] = resnet_model
    
    y_score_res = resnet_model.predict(X_val, verbose=0, batch_size=4)
    y_pred_res = np.argmax(y_score_res, axis=1)
    results_val["ResNet-50"] = accuracy_score(y_val, y_pred_res)
    f1_val["ResNet-50"] = f1_score(y_val, y_pred_res, average='weighted')
    
    y_val_bin_r = label_binarize(y_val, classes=np.unique(y_train))
    if y_val_bin_r.shape[1] == 1: y_val_bin_r = np.hstack((1 - y_val_bin_r, y_val_bin_r))
    y_score_res_bin = y_score_res if y_score_res.shape[1] > 1 else np.hstack((1 - y_score_res, y_score_res))
    fpr_r, tpr_r, _ = roc_curve(y_val_bin_r.ravel(), y_score_res_bin.ravel())
    auc_val["ResNet-50"] = auc(fpr_r, tpr_r)
    print(f"✅ ResNet-50 Metrics Loaded. Acc: {results_val['ResNet-50']*100:.2f}%")
else:
    print("WARNING: Saved ResNet-50 not found.")""",

"""# 6. Performance Scorecard
comparison_df = pd.DataFrame({
    'Backbone Model': list(results_val.keys()),
    'Accuracy': [results_val[m] for m in results_val.keys()],
    'F1 Score': [f1_val[m] for m in results_val.keys()],
    'ROC AUC': [auc_val[m] for m in results_val.keys()]
})

print("--- Deep Image Validation Performance Scorecard ---")
display(comparison_df.sort_values(by='Accuracy', ascending=False).style.background_gradient(cmap='Purples'))

# Performance Bar Chart
plt.figure(figsize=(10, 6))
bar_width = 0.25
index = np.arange(len(comparison_df['Backbone Model']))

plt.bar(index, comparison_df['Accuracy'], bar_width, label='Accuracy', color='cornflowerblue')
plt.bar(index + bar_width, comparison_df['F1 Score'], bar_width, label='F1 Score', color='coral')
plt.bar(index + 2*bar_width, comparison_df['ROC AUC'], bar_width, label='ROC AUC', color='mediumseagreen')

plt.xticks(index + bar_width, comparison_df['Backbone Model'])
plt.title('Validation Bounds across Image Backbones')
plt.legend()
plt.show()""",

"""# 7. Best Backbone Selection
best_model_name = max(results_val, key=results_val.get)
best_model_obj = models[best_model_name]
print(f"🏆 BEST PERFORMING IMAGE BACKBONE: {best_model_name}")""",

"""# 8. Visual Analytics
plt.figure(figsize=(12, 5))
for idx, (name, model) in enumerate(models.items()):
    plt.subplot(1, 2, idx + 1)
    y_pred_cm = np.argmax(model.predict(X_val, verbose=0, batch_size=4), axis=1)
    cm = confusion_matrix(y_val, y_pred_cm)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False)
    plt.title(f"{name} Confusion Matrix")
plt.tight_layout()
plt.show()""",

"""# 9. Extracting Feature Embeddings (512-Dim)
feature_extractor = Model(inputs=best_model_obj.input, outputs=best_model_obj.get_layer('latent_512').output)

def extract_and_save_embeddings(X_data, y_true, split_name):
    embeddings = feature_extractor.predict(X_data, verbose=0, batch_size=4)
    embed_cols = [f\"img_emb_{i}\" for i in range(512)]
    df_embeds = pd.DataFrame(embeddings, columns=embed_cols)
    df_embeds['True_Label'] = y_true
    file_path = os.path.join(drive_path, f"Image_{split_name}_Embeddings.csv")
    df_embeds.to_csv(file_path, index=False)
    print(f"-> Saved: {file_path}")
    return df_embeds

print("Extracting Neural Features...")
extract_and_save_embeddings(X_train, y_train, "Train")
val_embed_df = extract_and_save_embeddings(X_val, y_val, "Validation")
display(val_embed_df.head())""",

"""# 10. Final Model Save
model_save_path = os.path.join(drive_path, f"Best_Image_Backbone_{best_model_name.replace('-', '')}.keras")
best_model_obj.save(model_save_path)
print(f"✅ Final Model backed up: {model_save_path}")"""
]

# Generate cells
for code in code_cells:
    lines = [line + "\n" for line in code.split("\n")]
    if lines: lines[-1] = lines[-1].rstrip("\n")

    notebook["cells"].append({
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": lines
    })

with open('Phase5_Image_Model_Training.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Phase 5 Notebook (Low RAM Version) generated safely.")
