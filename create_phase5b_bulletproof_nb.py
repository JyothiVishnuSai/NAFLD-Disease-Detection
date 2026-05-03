import json
import os

# Phase 5b: Bulletproof Backbone Fine-Tuning 
# Objective: Force stability using SGD, NaN detection, and BN-locking.

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 5b: Bulletproof Backbone Fine-Tuning\n",
                "**The 'Zero-NaN' Strategy:**\n",
                "1. **Pre-Training Diagnostic**: Checks if your images or the model file already contain invalid math (NaNs).\n",
                "2. **SGD Optimizer**: Switched from Adam to **SGD with Momentum** for ultra-stable fine-tuning.\n",
                "3. **BatchNormalization Freeze**: Critical fix that prevents the loss from exploding.\n",
                "4. **Smaller Batch Size**: Set to 4 to provide more frequent, gradual weight updates."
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
                "import os\n",
                "import numpy as np\n",
                "import tensorflow as tf\n",
                "from tensorflow.keras.models import load_model\n",
                "from tensorflow.keras.optimizers import SGD\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "drive.mount('/content/drive')\n",
                "drive_path = '/content/drive/MyDrive/NAFLD_Project'\n",
                "print(f\"Workspace: {drive_path}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 2. DIAGNOSTIC: Check Data & Weights for NaNs\n",
                "data = np.load(os.path.join(drive_path, 'Multimodal_Dataset_Aligned.npz'))\n",
                "X_images = data['X_images']\n",
                "y_labels = data['y_labels']\n",
                "\n",
                "print(f\"-> Data Check: NaNs found in images? {np.isnan(X_images).any()}\")\n",
                "print(f\"-> Data Check: Infinite values found? {not np.isfinite(X_images).all()}\")\n",
                "\n",
                "model_path = os.path.join(drive_path, 'Best_Image_Backbone_EfficientNetB0.keras')\n",
                "model = load_model(model_path)\n",
                "\n",
                "nan_weights = False\n",
                "for w in model.get_weights():\n",
                "    if np.isnan(w).any():\n",
                "        nan_weights = True\n",
                "        break\n",
                "print(f\"-> Model Check: NaNs found in existing weights? {nan_weights}\")\n",
                "\n",
                "if nan_weights:\n",
                "    print(\"\\n⚠️ CRITICAL: Your model file is already corrupted with NaNs. Please reload the clean Phase 5 model!\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Bulletproof Training Config\n",
                "model.trainable = True\n",
                "\n",
                "# Freeze bottom 90% of model\n",
                "fine_tune_at = len(model.layers) - 30\n",
                "for layer in model.layers[:fine_tune_at]:\n",
                "    layer.trainable = False\n",
                "\n",
                "# FORCE BN FREEZE\n",
                "for layer in model.layers:\n",
                "    if 'BatchNormalization' in layer.__class__.__name__:\n",
                "        layer.trainable = False\n",
                "\n",
                "# Ultra-Stable SGD Optimizer\n",
                "stable_optimizer = SGD(\n",
                "    learning_rate=1e-6,\n",
                "    momentum=0.9,\n",
                "    nesterov=True, \n",
                "    clipnorm=1.0\n",
                ")\n",
                "\n",
                "model.compile(\n",
                "    optimizer=stable_optimizer, \n",
                "    loss='sparse_categorical_crossentropy', \n",
                "    metrics=['accuracy']\n",
                ")\n",
                "print(\"Model recompiled with Stable SGD.\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Stable Training\n",
                "print(\"Starting Bulletproof Fine-Tuning... (Loss should be numerical now)\")\n",
                "history = model.fit(\n",
                "    X_images, y_labels,\n",
                "    epochs=25,\n",
                "    batch_size=4, \n",
                "    validation_split=0.2,\n",
                "    verbose=1\n",
                ")\n",
                "\n",
                "model.save(os.path.join(drive_path, 'FineTuned_Image_Backbone_Elite.keras'))\n",
                "print(\"✅ Elite Backbone Saved Successfully.\")"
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

with open('Phase5b_Backbone_FineTuning_Bulletproof.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print("Bulletproof Phase 5b Notebook generated successfully.")
