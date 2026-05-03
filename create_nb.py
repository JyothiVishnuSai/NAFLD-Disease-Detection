import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Clinical Data Preprocessing\n",
        "This notebook preprocesses `Demo_data.csv` and `BEHSOF_images.csv` and prepares the data for downstream tasks."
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
"""# Mount Google Drive
from google.colab import drive
import os

drive.mount('/content/drive')
# You can change this path to a specific folder in your Drive
drive_path = '/content/drive/MyDrive/NAFLD_Project'
if not os.path.exists(drive_path):
    os.makedirs(drive_path)
print(f"Outputs will be saved to: {drive_path}")""",

"""import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer""",

"""# Load Datasets
# Upload 'Demo_data.csv' and 'BEHSOF_images.csv' to your Colab environment or place them in Google Drive
demo_path = 'Demo_data.csv'
behsof_path = 'BEHSOF_images.csv'

if not os.path.exists(demo_path):
    print("Missing Demo_data.csv! Please upload it.")
if not os.path.exists(behsof_path):
    print("Missing BEHSOF_images.csv! Please upload it.")

demo_df = pd.read_csv(demo_path)
behsof_df = pd.read_csv(behsof_path)
print("Demo Shape:", demo_df.shape)
print("BEHSOF Shape:", behsof_df.shape)""",

r"""# Clean PATIENT ID in BEHSOF to match Demo_data
# Example: '\Data\TAL01331' -> 'TAL01331'
if 'Patient ID' in behsof_df.columns:
    behsof_df['Patient ID'] = behsof_df['Patient ID'].apply(lambda x: str(x).replace('\\Data\\', '').strip() if isinstance(x, str) else x)

# Merge datasets on Patient ID
merged_df = pd.merge(demo_df, behsof_df, on='Patient ID', how='inner', suffixes=('', '_behsof'))
print("Merged Shape:", merged_df.shape)
merged_df.head()""",

"""# Preprocessing
# Identifying Target Variable (e.g., 'Steatosis stage' or 'Fibroscan S')
target_col = 'Steatosis stage'

# Separate Features (X) and Target (y)
y = merged_df[target_col]
X = merged_df.drop(columns=['Patient ID', target_col])

# Drop duplicate columns from merge if they exist
cols_to_drop = [c for c in X.columns if '_behsof' in c]
X = X.drop(columns=cols_to_drop)

# Convert categorical features (like 'sex') to numeric using one-hot encoding
X = pd.get_dummies(X, drop_first=True)

# Handle Missing Values
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# Scale Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Encode Target Labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(np.unique(y_encoded))

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("Number of Classes:", num_classes)""",

"""# Save Data for External Model Training to Google Drive
# Recombining for save logic
train_features_df = pd.DataFrame(X_train, columns=X.columns)
train_features_df['Target'] = y_train

test_features_df = pd.DataFrame(X_test, columns=X.columns)
test_features_df['Target'] = y_test

train_save_path = f"{drive_path}/Preprocessed_Train.csv"
test_save_path = f"{drive_path}/Preprocessed_Test.csv"

train_features_df.to_csv(train_save_path, index=False)
test_features_df.to_csv(test_save_path, index=False)

print(f"Preprocessed data successfully saved to '{train_save_path}' and '{test_save_path}'.")
"""
]

for code in code_cells:
    lines = [line + "\n" for line in code.split("\n")]
    if lines:
        lines[-1] = lines[-1].strip() # remove trailing newline from last line

    notebook["cells"].append({
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": lines
    })

with open('Clinical_Preprocessing.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully.")
