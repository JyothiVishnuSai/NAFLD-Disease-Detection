import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import numpy as np

path = 'models'

print("--- Inspecting Image Backbone ---")
try:
    backbone = load_model(os.path.join(path, 'FineTuned_Image_Backbone_Elite.keras'))
    backbone.summary()
    print(f"\nModel Inputs: {backbone.inputs}")
    print(f"Model Outputs: {backbone.outputs}")
    
    # Try to find target layer for Grad-CAM
    target_layer = None
    for layer in reversed(backbone.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                target_layer = layer
                print(f"Found potential Grad-CAM layer: {layer.name} with shape {shape}")
                break
        except:
            continue
    
    if not target_layer:
        # Check if it's a nested model (like EfficientNet backbone inside)
        for layer in backbone.layers:
            if hasattr(layer, 'layers'):
                print(f"Layer {layer.name} is a nested model. Searching inside...")
                for sub_layer in reversed(layer.layers):
                    try:
                        shape = sub_layer.output.shape
                        if len(shape) == 4:
                            target_layer = sub_layer
                            print(f"Found potential Grad-CAM layer inside {layer.name}: {sub_layer.name} with shape {shape}")
                            break
                    except:
                        continue
                if target_layer: break

except Exception as e:
    print(f"Error inspecting backbone: {e}")

print("\n--- Inspecting Clinical Model ---")
try:
    clin_m = joblib.load(os.path.join(path, 'Best_Clinical_Model_Refined.joblib'))
    print(f"Clinical Model Type: {type(clin_m)}")
    # Test SHAP
    import shap
    X_test = np.random.rand(1, 11)
    try:
        explainer = shap.Explainer(clin_m, X_test)
        shap_values = explainer(X_test)
        print("SHAP Explainer success")
    except Exception as se:
        print(f"SHAP Test Error: {se}")
except Exception as e:
    print(f"Error inspecting clinical model: {e}")
