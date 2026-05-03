import json
import os

# Phase 5b: Stable Backbone Fine-Tuning (Elite Performance Upgrade)
# Fixes: Frozen BatchNormalization and Gradient Clipping to prevent 'loss: nan'

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 5b: Stable Backbone Fine-Tuning (Specialization)\n",
                "**The Stability Fix:**\n",
                "To prevent `loss: nan` and exploding gradients while specialized on Liver Ultrasound:\n",
                "1. **Keep BatchNormalization Frozen**: We unfreeze Conv layers but keep BN layers in inference mode.\n",
                "2. **Gradient Clipping**: Prevents extreme weight updates.\n",
                "3. **Ultra-Low Learning Rate**: Sets specialization speed to `5e-6`.\n",
                "\n",
                "**Objective:** Target a valid loss and climbing accuracy for the 3 stages."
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
                "from tensorflow.keras.layers import RandomFlip, RandomRotation, RandomZoom\n",
                "from tensorflow.keras.optimizers import Adam\n",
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
                "# 2. Load Aligned Data & Backbone\n",
                "data = np.load(os.path.join(drive_path, 'Multimodal_Dataset_Aligned.npz'))\n",
                "X_images = data['X_images']\n",
                "y_labels = data['y_labels']\n",
                "\n",
                "model_path = os.path.join(drive_path, 'Best_Image_Bbackbone_EfficientNetB0.keras')\n",
                "if not os.path.exists(model_path):\n",
                "    model_path = os.path.join(drive_path, 'Best_Image_Backbone_EfficientNetB0.keras')\n",
                "model = load_model(model_path)\n",
                "print(f\"Original Backbone Loaded. Samples: {X_images.shape[0]}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 3. Stable Unfreezing Strategy\n",
                "model.trainable = True\n",
                "\n",
                "fine_tune_at = len(model.layers) - 40 \n",
                "\n",
                "for layer in model.layers[:fine_tune_at]:\n",
                "    layer.trainable = False\n",
                "\n",
                "for layer in model.layers:\n",
                "    if 'BatchNormalization' in layer.__class__.__name__:\n",
                "        layer.trainable = False\n",
                "\n",
                "model.compile(\n",
                "    optimizer=Adam(learning_rate=5e-6, clipnorm=1.0), \n",
                "    loss='sparse_categorical_crossentropy', \n",
                "    metrics=['accuracy']\n",
                ")\n",
                "\n",
                "model.summary()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 4. Training (Monitoring for NaN recovery)\n",
                "data_augmentation = tf.keras.Sequential([\n",
                "    RandomFlip(\"horizontal_and_vertical\"),\n",
                "    RandomRotation(0.1),\n",
                "    RandomZoom(0.05)\n",
                "])\n",
                "\n",
                "print(\"Starting Stable Specialization Fine-Tuning...\")\n",
                "history = model.fit(\n",
                "    data_augmentation(X_images), y_labels,\n",
                "    epochs=25,\n",
                "    batch_size=8,\n",
                "    validation_split=0.2,\n",
                "    verbose=1\n",
                ")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 5. Save and Visualize\n",
                "fine_tuned_path = os.path.join(drive_path, 'FineTuned_Image_Backbone.keras')\n",
                "model.save(fine_tuned_path)\n",
                "\n",
                "plt.figure(figsize=(10, 4))\n",
                "plt.subplot(1, 2, 1)\n",
                "plt.plot(history.history['accuracy'], label='Train Acc')\n",
                "plt.plot(history.history['val_accuracy'], label='Val Acc')\n",
                "plt.title('Accuracy Growth')\n",
                "plt.legend()\n",
                "\n",
                "plt.subplot(1, 2, 2)\n",
                "plt.plot(history.history['loss'], label='Train Loss')\n",
                "plt.plot(history.history['val_loss'], label='Val Loss')\n",
                "plt.title('Loss Stability')\n",
                "plt.legend()\n",
                "plt.show()"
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

with open('Phase5b_Backbone_FineTuning.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print("Phase 5b Notebook generated successfully.")
