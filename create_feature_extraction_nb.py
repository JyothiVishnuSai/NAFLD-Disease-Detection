import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Phase 5: Deep Neural Feature Extraction\n",
        "**Purpose:**\n",
        "This notebook loads your best performing pre-trained model and extracts the 512-dimensional latent embeddings from your image dataset. These embeddings are essential for the final Hybrid Fusion model."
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
"""# 1. Mount Drive and Imports
from google.colab import drive
import os
import pandas as pd
import numpy as np
import gc
import tensorflow as tf
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split

drive.mount('/content/drive')
drive_path = '/content/drive/MyDrive/NAFLD_Project'""",

"""# 2. Load Image Data
npz_path = os.path.join(drive_path, 'BEHSOF_preprocessed_images.npz')
if not os.path.exists(npz_path):
    npz_path = os.path.join(drive_path, 'BEHSOF_Preprocessed_Images.npz')

print(f"Loading image data from {npz_path}...")
data = np.load(npz_path)
X_full = data['images']
y_full = data['labels']

# Re-create the 80/20 split (using same random_state=42 as training)
X_train, X_val, y_train, y_val = train_test_split(X_full, y_full, test_size=0.20, random_state=42, stratify=y_full)

# Clear original data to save RAM
del X_full, y_full, data
gc.collect()

print(f"Data Loaded: Train={X_train.shape[0]}, Val={X_val.shape[0]}")""",

"""# 3. Load the Best Model
# Update the filename below if your best model has a different name
# Possible: 'Best_Image_Backbone_ResNet50.keras' or 'Best_Image_Backbone_EfficientNetB0.keras'

model_names = ['Best_Image_Backbone_ResNet50.keras', 'Best_Image_Backbone_EfficientNetB0.keras']
model_path = None

for m in model_names:
    p = os.path.join(drive_path, m)
    if os.path.exists(p):
        model_path = p
        break

if model_path:
    print(f"Loading Best Model from: {model_path}")
    best_model = tf.keras.models.load_model(model_path)
    
    # Create the Feature Extractor (maps to 'latent_512' layer)
    # Note: We use the layer name 'latent_512' defined in our architecture
    feature_extractor = Model(inputs=best_model.input, outputs=best_model.get_layer('latent_512').output)
    print("✅ Feature Extractor ready.")
else:
    print("❌ ERROR: No saved model found in Drive. Run the training notebook first.")""",

"""# 4. Extract and Save Embeddings to CSV
def extract_and_save(X_data, y_true, split_name):
    print(f"Processing {split_name} split...")
    # Using small batch size for RAM safety
    embeddings = feature_extractor.predict(X_data, verbose=1, batch_size=4)
    
    # Create DataFrame
    embed_cols = [f"img_emb_{i}" for i in range(512)]
    df = pd.DataFrame(embeddings, columns=embed_cols)
    df['True_Label'] = y_true
    
    # Save to Drive
    out_path = os.path.join(drive_path, f"Image_{split_name}_Embeddings.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Saved embeddings to: {out_path}\\n")
    return df

# Run Extraction
train_df = extract_and_save(X_train, y_train, "Train")
val_df = extract_and_save(X_val, y_val, "Validation")

print("--- Extraction Complete ---")
print("Top 5 Training Embeddings:")
display(train_df.head())"""
]

# Generate cells
for code in code_cells:
    lines = [line + "\n" for line in code.split("\n")]
    if lines: lines[-1] = lines[-1].rstrip("\n")
    notebook["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines})

with open('Phase5_Feature_Extraction.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Phase 5 Feature Extraction Notebook generated successfully.")
