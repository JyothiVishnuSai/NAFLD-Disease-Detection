import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import tensorflow as tf
import shap
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model, Model
from PIL import Image
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Elite Diagnostic Hub", layout="wide", page_icon="🩺")

# --- GLOBAL CSS & ANIMATIONS ---
st.markdown("""
<style>
    /* Baby Light Blue Background */
    .stApp { 
        background-color: #F0F9FF !important; 
        animation: fadeIn 1.2s ease-in-out;
    }

    /* Professional Text & Labels */
    h1, h2, h3, h4, h5, h6, p, label { 
        color: #0C4A6E !important; 
        font-family: 'Inter', sans-serif !important; 
    }

    @keyframes fadeIn {
        0% { opacity: 0; }
        100% { opacity: 1; }
    }
    
    .branding-header {
        background: linear-gradient(135deg, #0369A1 0%, #075985 100%);
        padding: 2.5rem; border-radius: 15px; color: white; margin-bottom: 2rem;
    }
    .branding-header h1, .branding-header p { color: #FFFFFF !important; }
    
    /* UNIVERSAL INPUT SYNC (Number, Selectbox, Uploader) */
    .stNumberInput div div, .stSelectbox div div, .stFileUploader section, [data-baseweb="select"] {
        background-color: #F0FDF4 !important; /* Baby Green */
        border: 1px solid #DCFCE7 !important;
        border-radius: 10px !important;
        transition: all 0.3s ease;
    }

    /* Ensure selectbox text and arrow are visible */
    .stSelectbox div[data-baseweb="select"] div, .stSelectbox div[data-baseweb="select"] svg {
        color: #0C4A6E !important;
        fill: #0C4A6E !important;
    }
    
    /* Make + and - Black and remove their dark background */
    .stNumberInput button {
        background-color: transparent !important;
        color: #000000 !important;
        border: none !important;
    }
    .stNumberInput button:hover {
        background-color: #DCFCE7 !important;
        color: #000000 !important;
    }
    
    input {
        color: #065F46 !important;
        font-weight: 500 !important;
    }

    /* Fix Button Visibility & Pulse */
    .stButton>button {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        color: #FFFFFF !important;
        font-weight: bold !important;
        border: none !important;
        width: 100%;
        padding: 0.8rem !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.2);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(2, 132, 199, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# --- REFINED XAI FUNCTIONS ---
def get_gradcam_ultra(img_array, model):
    """Accumulation-Optimized Medical Grad-CAM."""
    try:
        backbone = next((l for l in model.layers if hasattr(l, 'layers')), model)
        target_layer_name = "block5c_expand_conv" 
        try:
            target_layer = backbone.get_layer(target_layer_name)
        except:
            target_layer = next(l for l in reversed(backbone.layers) if len(l.output.shape) == 4)
        grad_model = tf.keras.Model(backbone.inputs, [target_layer.output, backbone.output])
        def predict_head(features, full_model, backbone_layer):
            x = features
            found = False
            for layer in full_model.layers:
                if layer == backbone_layer: found = True; continue
                if found: x = layer(x)
            return x
        with tf.GradientTape() as tape:
            img_t = tf.cast(img_array, tf.float32)
            conv_outs, bb_feats = grad_model(img_t)
            preds = predict_head(bb_feats, model, backbone)
            class_idx = tf.argmax(preds[0])
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_outs)
        weights_mean = tf.reduce_mean(grads, axis=(0, 1, 2))
        weights_max = tf.reduce_max(grads, axis=(0, 1, 2))
        weights = (weights_mean + weights_max) / 2.0
        heatmap = conv_outs[0] @ weights[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = np.maximum(heatmap, 0)
        v_max = np.percentile(heatmap, 90)
        heatmap = np.clip(heatmap, 0, v_max + 1e-10)
        heatmap /= (np.max(heatmap) + 1e-10)
        heatmap_np = heatmap.numpy() if hasattr(heatmap, 'numpy') else heatmap
        heatmap = cv2.GaussianBlur(heatmap_np, (5, 5), 0)
        grayscale = np.mean(img_array[0], axis=-1)
        mask = cv2.resize(grayscale, (heatmap.shape[1], heatmap.shape[0]))
        mask = (mask / (np.max(mask) + 1e-10)) ** 0.5 
        heatmap = heatmap * mask
        return heatmap
    except Exception as e:
        print(f"Accumulation Grad-CAM Error: {e}")
        return None

@st.cache_resource
def load_assets():
    try:
        path = 'models'
        backbone = load_model(os.path.join(path, 'FineTuned_Image_Backbone_Elite.keras'))
        embed_layer = next(l for l in backbone.layers if isinstance(l, tf.keras.layers.Dense) and l.units == 512)
        feat_extractor = Model(inputs=backbone.input, outputs=embed_layer.output)
        clin_m = joblib.load(os.path.join(path, 'Best_Clinical_Model_Refined.joblib'))
        scl = joblib.load(os.path.join(path, 'clinical_scaler_refined.joblib'))
        hybrid_p = os.path.join(path, 'Ultimate_NAFLD_Hybrid_Model.joblib')
        if not os.path.exists(hybrid_p): hybrid_p = os.path.join(path, 'Ultimate_Binary_Hybrid.joblib')
        hybrid_m = joblib.load(hybrid_p)
        return backbone, feat_extractor, clin_m, scl, hybrid_m
    except: return None, None, None, None, None

full_img_m, extractor, clin_m, scaler, hybrid_m = load_assets()

# --- APP NAVIGATION ---
if 'page' not in st.session_state: st.session_state.page = 'input'
if 'pred_data' not in st.session_state: st.session_state.pred_data = None

st.markdown("""<div class="branding-header"><h1>🩺 Elite Diagnostic Suite</h1><p>Multimodal AI Insight Hub • Version 3.7 Stable</p></div>""", unsafe_allow_html=True)

# --- PAGE: INPUT ---
if st.session_state.page == 'input':
    st.markdown("### 🧬 Step 1: Admission")
    st.markdown("#### 📊 Clinical Data")
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        age = st.number_input("Age", 18, 95, 45)
        gen = st.selectbox("Sex", ["Male", "Female"])
        bmi = st.number_input("BMI", 10.0, 50.0, 26.5)
        waist = st.number_input("Waist (cm)", 50, 150, 92)
        alt = st.number_input("ALT (U/L)", 1, 300, 35)
        ast = st.number_input("AST (U/L)", 1, 300, 30)
    with c_right:
        glu = st.number_input("Glucose", 50, 400, 105)
        chol = st.number_input("Total Chol", 100, 500, 190)
        ldl = st.number_input("LDL", 50, 300, 110)
        hdl = st.number_input("HDL", 10, 150, 45)
        trig = st.number_input("Triglycerides", 50, 600, 150)
    
    st.markdown("---")
    st.markdown("#### 📸 Ultrasound Visual")
    up = st.file_uploader("Upload Image", type=['jpg','jpeg','png'])
    if up:
        raw_img = Image.open(up).convert('RGB')
        st.image(raw_img, caption="ROI Scan", width=400)
    else: st.info("Waiting for Scan...")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 EXECUTE DIAGNOSTIC HUB"):
        if not up: st.error("Image required.")
        else:
            img_p = np.array(raw_img); img_p = cv2.resize(img_p, (224, 224)); 
            img_p = img_p.astype('float32') / 255.0; img_in = np.expand_dims(img_p, axis=0)
            emb = extractor.predict(img_in, verbose=0)
            gv = 2 if gen=="Male" else 1; 
            cv = np.array([[age,gv,bmi,waist,alt,ast,glu,chol,ldl,hdl,trig]])
            scl_cv = scaler.transform(cv); cp = clin_m.predict_proba(scl_cv)
            fused = np.concatenate([emb, cp], axis=1); final_prob = hybrid_m.predict_proba(fused)[0]
            st.session_state.pred_data = {'final_prob': final_prob, 'clin_prob': cp[0], 'img_proc': img_p, 'img_input': img_in, 'scaled_clin': scl_cv}
            st.session_state.page = 'report'; st.rerun()

# --- PAGE: REPORT ---
else:
    st.markdown("### 📜 Step 2: Diagnostic Report")
    data = st.session_state.pred_data
    fc = np.argmax(data['final_prob']); conf = data['final_prob'][fc] * 100
    if fc == 0:
        st.markdown(f"<div style='background-color:#DCFCE7; border:2px solid #16A34A; color:#166534; padding:2rem; border-radius:12px; text-align:center;'><h1>LIVER STATUS: NORMAL</h1><p style='font-size:1.5rem;'>Confidence: {conf:.2f}%</p></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='background-color:#FEE2E2; border:2px solid #DC2626; color:#991B1B; padding:2rem; border-radius:12px; text-align:center;'><h1>LIVER STATUS: NAFLD DETECTED</h1><p style='font-size:1.5rem;'>Confidence: {conf:.2f}%</p></div>", unsafe_allow_html=True)
    
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### 🖼️ Image diagnostic weighting (Grad-CAM)")
        hmap = get_gradcam_ultra(data['img_input'], full_img_m)
        if hmap is not None:
            h_res = cv2.resize(hmap, (224, 224))
            h_col = cv2.applyColorMap(np.uint8(255*h_res), cv2.COLORMAP_JET)
            h_col = cv2.cvtColor(h_col, cv2.COLOR_BGR2RGB)
            orig_img = np.uint8(255*data['img_proc'])
            super_im = cv2.addWeighted(orig_img, 0.6, h_col, 0.4, 0)
            st.image(super_im, use_container_width=True)
        else: st.warning("Visual heatmap is processing.")
    with c2:
        st.markdown("#### 📊 Clinical Weighting Analysis (SHAP)")
        try:
            background = np.zeros_like(data['scaled_clin'])
            if "LogisticRegression" in str(type(clin_m)): explainer = shap.LinearExplainer(clin_m, background)
            else: explainer = shap.Explainer(clin_m, background)
            shap_val = explainer(data['scaled_clin'])
            feat_n = ['Age','Gen','BMI','Waist','ALT','AST','Sugar','Chol','LDL','HDL','Trig']
            fig, ax = plt.subplots(figsize=(8, 5))
            if len(shap_val.values.shape) == 3:
                s_vals = shap_val.values[0, :, 1]
                if hasattr(shap_val.base_values, 'shape'): b_val = shap_val.base_values[0, 1] if len(shap_val.base_values.shape) == 2 else shap_val.base_values[1]
                else: b_val = shap_val.base_values[1] if hasattr(shap_val.base_values, '__len__') else shap_val.base_values
            else:
                s_vals = shap_val.values[0]; b_val = shap_val.base_values[0] if hasattr(shap_val.base_values, '__len__') else shap_val.base_values
            exp_plot = shap.Explanation(values=s_vals, base_values=b_val, data=data['scaled_clin'][0], feature_names=feat_n)
            shap.plots.bar(exp_plot, show=False, ax=ax)
            plt.tight_layout(); st.pyplot(fig)
        except Exception as e: st.error(f"SHAP Error: {e}")

    if st.button("⬅️ DISMISS & NEW ADMISSION"):
        st.session_state.page = 'input'; st.session_state.pred_data = None; st.rerun()

st.markdown("---")
st.markdown("<div style='text-align: center; opacity: 0.6;'>Elite Diagnostic Suite v3.7 | Powered by Hybrid XAI</div>", unsafe_allow_html=True)
