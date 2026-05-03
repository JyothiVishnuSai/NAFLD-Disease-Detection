import json

notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# BEHSOF Image Preprocessing\n",
        "This notebook assumes you have uploaded the `BEHSOF` folder (containing `NAFLD` and `Non-NAFLD` subfolders) to your Google Drive.\n",
        "\n",
        "It performs:\n",
        "1. Image loading\n",
        "2. Resizing to 224x224 (Standard for ResNet / CNNs)\n",
        "3. Normalization (scaling pixels from 0-255 to 0.0-1.0)\n",
        "4. Data Augmentation (Horizontal flips, mild rotations)\n",
        "5. Saving flattened arrays to Drive for model training"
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
"""# 1. Mount Google Drive and Setup Paths
from google.colab import drive
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

drive.mount('/content/drive')

# IMPORTANT: Update this path to exactly where you uploaded the BEHSOF folder in your Google Drive!
# Example: '/content/drive/MyDrive/BEHSOF'
behsof_path = '/content/drive/MyDrive/BEHSOF'

# Output directory in Drive
output_path = '/content/drive/MyDrive/NAFLD_Project'
if not os.path.exists(output_path):
    os.makedirs(output_path)
    
print(f"Ready to process images from: {behsof_path}")""",

"""# 2. Define Preprocessing & Augmentation Logic
IMG_SIZE = 224  # Highly compatible with ResNet, EfficientNet, etc.
classes = ['NAFLD', 'Non-NAFLD']

data = []
labels = []

def augment_image(img):
    aug_images = [img] # Keep original
    
    # 1. Horizontal Flip
    aug_images.append(cv2.flip(img, 1))
    
    # 2. Mild Rotation (+15 degrees)
    M_pos = cv2.getRotationMatrix2D((IMG_SIZE/2, IMG_SIZE/2), 15, 1.0)
    aug_images.append(cv2.warpAffine(img, M_pos, (IMG_SIZE, IMG_SIZE)))
    
    # 3. Mild Rotation (-15 degrees)
    M_neg = cv2.getRotationMatrix2D((IMG_SIZE/2, IMG_SIZE/2), -15, 1.0)
    aug_images.append(cv2.warpAffine(img, M_neg, (IMG_SIZE, IMG_SIZE)))
    
    return aug_images

print("Functions defined. Proceed to process images.")""",

"""# 3. Execute Loading, Resizing, Normalizing, and Augmentation
print("Starting image processing... this might take a minute depending on folder size.")
if not os.path.exists(behsof_path):
    print(f"ERROR: Cannot find {behsof_path}. Please check your Drive paths!")
else:
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(behsof_path, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory not found -> {class_dir}")
            continue
            
        img_count = 0
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            try:
                # Read image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Convert BGR to RGB (Since OpenCV loads in BGR format)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Resize
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                
                # Normalize (Scale between 0 and 1)
                img = img.astype('float32') / 255.0
                
                # Augment
                augmented_set = augment_image(img)
                
                # Store
                for aug_img in augmented_set:
                    data.append(aug_img)
                    labels.append(label_idx)
                    
                img_count += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                
        print(f"Processed {img_count} original images for {class_name}")

    data = np.array(data)
    labels = np.array(labels)

    print(f"\\n--- PROCESSING COMPLETE ---")
    print(f"Total processed images (including augmentations): {len(data)}")
    print(f"Data shape: {data.shape}")
    print(f"Labels shape: {labels.shape}")""",

"""# 4. Preview Processed Images
if len(data) > 0:
    plt.figure(figsize=(12, 4))
    for i in range(4):
        plt.subplot(1, 4, i+1)
        # Select random images to visualize
        idx = np.random.randint(0, len(data))
        plt.imshow(data[idx])
        class_name = classes[labels[idx]]
        plt.title(class_name)
        plt.axis("off")
    plt.tight_layout()
    plt.show()""",

"""# 5. Save the Numpy Arrays back to Google Drive
if len(data) > 0:
    save_file = os.path.join(output_path, 'BEHSOF_Preprocessed_Images.npz')
    print(f"Saving to {save_file} ... please wait.")
    
    # Save the numpy arrays in a compressed npz format
    np.savez_compressed(save_file, images=data, labels=labels)
    
    print("SUCCESS: Image data preserved securely in Google Drive!")"""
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
with open('BEHSOF_Image_Preprocessing.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully.")
