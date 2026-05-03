import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Multimodal Dataset Alignment and Preprocessing\n",
        "This notebook assumes you have uploaded the `NFLD_UltraSound_Image_&_Clinical_Dataset` folder to your Google Drive.\n",
        "\n",
        "It will:\n",
        "1. Load and clean `Clinical_data.xlsx`.\n",
        "2. Perform patient-level mapping by finding the corresponding ultrasound scan for each clinical record.\n",
        "3. Preprocess the images (resize, normalize).\n",
        "4. Combine both streams into paired numpy arrays (`X_images`, `X_clinical`, `y_labels`).\n",
        "5. Save the finalized multimodal dataset back to Google Drive."
      ]
    }
  ],
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "display_name": "Python 3",
      "name": "python3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 0
}

code_cells = [
"""# 1. Mount Google Drive and Import Libraries
from google.colab import drive
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

drive.mount('/content/drive')

# IMPORTANT: Update this variable if your folder has a different name or path in Drive!
# Example: '/content/drive/MyDrive/NFLD_UltraSound_Image_&_Clinical_Dataset'
base_dataset_path = '/content/drive/MyDrive/NFLD_UltraSound_Image_&_Clinical_Dataset'
clinical_excel_path = os.path.join(base_dataset_path, 'Clinical_data.xlsx')
image_base_directory = os.path.join(base_dataset_path, 'images')

# Output Path
output_drive_path = '/content/drive/MyDrive/NAFLD_Project'
if not os.path.exists(output_drive_path):
    os.makedirs(output_drive_path)
    
print("Paths successfully established.")""",

"""# 2. Process Clinical Data
print("Loading Clinical data...")
if not os.path.exists(clinical_excel_path):
    print(f"ERROR: Cannot find {clinical_excel_path}. Please check your Drive path.")
else:
    df = pd.read_excel(clinical_excel_path)
    
    # 2.1 Handle Missing Values natively using Medians
    features = ['Age', 'Gender(Female=1,Male=2)', 'BMI', 'Waist_cm', 'ALT', 'AST', 
                'Glucose', 'Cholesterol', 'LDL', 'HDL', 'Triglycerides']
    
    # Apply Simple Imputer
    imputer = SimpleImputer(strategy='median')
    df[features] = imputer.fit_transform(df[features])
    
    # 2.2 Scale Features
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])
    
    print(f"Clinical Data Loaded. Shape: {df.shape}")
    display(df.head())""",

"""# 3. Patient Level Mapping & Image Processing
IMG_SIZE = 224

X_images = []
X_clinical = []
y_labels = []
patient_ids_found = []

# BINARY STRATEGY: 0=Normal, 1=NAFLD (Diseased)
class_map = {0: 'normal', 1: 'nafld'} 
target_col = 'Liver Grade( Normal=0, Benign=1, Malignant=2)'

print("Starting binary patient mapping & image processing...")
if 'df' in locals():
    for index, patient_row in df.iterrows():
        patient_id = patient_row['ID']
        raw_label = int(patient_row[target_col])
        
        # Binary assignment: 0 stays 0, anything else (1 or 2) becomes 1
        label = 0 if raw_label == 0 else 1
        subfolder = 'normal' if label == 0 else 'nafld'
        
        # Build image path (looking in 'normal' or 'nafld' folders)
        img_path = os.path.join(image_base_directory, subfolder, f"{patient_id}.jpg")
        
        # Fallback check: if 'nafld' folder doesn't exist, try 'benign'/'malignant' as folders
        if not os.path.exists(img_path) and label == 1:
            for alt in ['benign', 'malignant']:
                alt_path = os.path.join(image_base_directory, alt, f"{patient_id}.jpg")
                if os.path.exists(alt_path):
                    img_path = alt_path
                    break

        if os.path.exists(img_path):
            try:
                img = cv2.imread(img_path)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype('float32') / 255.0  
                
                clinical_vector = patient_row[features].values.astype('float32')
                
                X_images.append(img)
                X_clinical.append(clinical_vector)
                y_labels.append(label)
                patient_ids_found.append(patient_id)
            except Exception as e:
                print(f"Error {patient_id}: {e}")

    X_images, X_clinical, y_labels = np.array(X_images), np.array(X_clinical), np.array(y_labels)
    print(f"Processed {len(X_images)} patients (Binary Mode: Normal vs NAFLD)")""",

"""# 4. Preview Multimodal Pairing
if len(X_images) > 0:
    plt.figure(figsize=(12, 4))
    for i in range(min(4, len(X_images))):
        plt.subplot(1, 4, i+1)
        # Select random images to visualize
        idx = np.random.randint(0, len(X_images))
        plt.imshow(X_images[idx])
        class_name = class_map[y_labels[idx]]
        patient = patient_ids_found[idx]
        plt.title(f"ID: {patient} \\nClass: {class_name}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()""",

"""# 5. Save Cohesive Dataset to Google Drive
if len(X_images) > 0:
    save_file = os.path.join(output_drive_path, 'Multimodal_Dataset_Aligned.npz')
    print(f"Saving fully mapped multimodal dataset to {save_file} ...")
    
    # Compress standard variables and save into Drive
    np.savez_compressed(
        save_file, 
        X_images=X_images, 
        X_clinical=X_clinical, 
        y_labels=y_labels,
        patient_ids=np.array(patient_ids_found) # Good for tracking logic
    )
    
    print("SUCCESS: Unified paired dataset saved to Drive!")"""
]

# Generate cells
for code in code_cells:
    lines = [line + "\n" for line in code.split("\n")]
    if lines:
        lines[-1] = lines[-1].strip()

    notebook["cells"].append({
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": lines
    })

# Write to .ipynb file
with open('Multimodal_Unified_Preprocessing.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully.")
