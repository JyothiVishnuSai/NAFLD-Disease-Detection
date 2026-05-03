import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

path = 'models'

print("--- Inspecting Image Backbone ---")
try:
    backbone = load_model(os.path.join(path, 'FineTuned_Image_Backbone_Elite.keras'))
    backbone.summary()
    print("\nLast few layers:")
    for layer in backbone.layers[-10:]:
        print(f"Layer: {layer.name}, Type: {type(layer)}, Output Shape: {layer.output_shape}")
except Exception as e:
    print(f"Error loading backbone: {e}")

print("\n--- Inspecting Clinical Model ---")
try:
    clin_m = joblib.load(os.path.join(path, 'Best_Clinical_Model_Refined.joblib'))
    print(f"Clinical Model Type: {type(clin_m)}")
    if hasattr(clin_m, 'get_params'):
        print(f"Params: {clin_m.get_params()}")
except Exception as e:
    print(f"Error loading clinical model: {e}")

print("\n--- Inspecting Hybrid Model ---")
try:
    hybrid_p = os.path.join(path, 'Ultimate_NAFLD_Hybrid_Model.joblib')
    if not os.path.exists(hybrid_p): hybrid_p = os.path.join(path, 'Ultimate_Binary_Hybrid.joblib')
    hybrid_m = joblib.load(hybrid_p)
    print(f"Hybrid Model Type: {type(hybrid_m)}")
except Exception as e:
    print(f"Error loading hybrid model: {e}")
