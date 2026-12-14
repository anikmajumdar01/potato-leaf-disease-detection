import os
import time
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

import torch
import torch.nn as nn
from torchvision import models, transforms

# Page setup
st.set_page_config(
    page_title="আলু পাতার রোগ নির্ণয় | Crop Disease Diagnosis",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


# --- Helper to load external HTML, CSS, JS files ---
def load_asset(filename):
    path = os.path.join(ASSETS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# Inject external CSS & Header HTML
st.markdown(f"<style>{load_asset('style.css')}</style>", unsafe_allow_html=True)
st.markdown(load_asset("header.html"), unsafe_allow_html=True)

CLASS_NAMES = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']
DEVICE = torch.device("cpu")

# Bangla Localization Database (BARI & DAE Source)
BANGLA_DATABASE = {
    "Potato___Early_blight": {
        "name": "আলুর আগাম ধসা রোগ (Early Blight)",
        "symptoms": "পাতার ওপর গাঢ় বাদামী বা কালো রঙের গোলাকার দাগ পড়ে যা দেখতে চাকার মতো মনে হয়।",
        "remedy": (
            "১. আক্রান্ত পাতা কেটে পুড়িয়ে ফেলতে হবে।\n"
            "২. প্রতি লিটার পানিতে ২ গ্রাম 'ম্যানকোজেব' (Mancozeb) বা 'অ্যাজোক্সিস্ট্রোবিন' "
            "মিশিয়ে ৭-১০ দিন পরপর স্প্রে করতে হবে।\n"
            "৩. জমিতে সুষম সার ও পরিমিত সেচ নিশ্চিত করতে হবে।"
        ),
        "source": "BARI & DAE (Krishoker Janala)"
    },
    "Potato___Late_blight": {
        "name": "আলুর নাবি ধসা বা মড়ক রোগ (Late Blight)",
        "symptoms": "পাতার কিনারায় পানিভেজা কালচে দাগ দেখা যায় এবং খুব দ্রুত পুরো গাছ পচে যায়।",
        "remedy": (
            "১. দ্রুত আক্রান্ত গাছ সরিয়ে ফেলতে হবে।\n"
            "২. প্রতি লিটার পানিতে ২ গ্রাম 'রিডোমিল গোল্ড' বা 'মেলোডি ডুও' (Mancozeb + Metalaxyl) "
            "মিশিয়ে পাতার ওপর ও নিচে স্প্রে করতে হবে।\n"
            "৩. মেঘলা ও কুয়াশাচ্ছন্ন আবহাওয়ায় সেচ বন্ধ রাখতে হবে।"
        ),
        "source": "BARI & DAE (Krishoker Janala)"
    },
    "Potato___healthy": {
        "name": "সুস্থ আলুর পাতা (Healthy Leaf)",
        "symptoms": "পাতায় কোনো রোগের দাগ বা লক্ষণ নেই। গাছ সম্পূর্ণ সুস্থ আছে।",
        "remedy": "কোনো ছত্রাকনাশক দেওয়ার প্রয়োজন নেই। নিয়মিত আগাছা পরিষ্কার রাখুন এবং স্বাভাবিক পরিচর্যা চালিয়ে যান।",
        "source": "BARI & DAE (Krishoker Janala)"
    }
}


# --- CV Preprocessing Modules ---
class ColorCorrectionCLAHE:
    def __call__(self, img):
        img_np = np.array(img)
        img_np = cv2.GaussianBlur(img_np, (3, 3), 0)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


class BackgroundMaskingHSV:
    def __call__(self, img):
        img_np = np.array(img)
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        green_mask = cv2.inRange(hsv, np.array([25, 35, 35]), np.array([95, 255, 255]))
        lesion_mask = cv2.inRange(hsv, np.array([5, 30, 20]), np.array([25, 255, 220]))
        leaf_mask = cv2.bitwise_or(green_mask, lesion_mask)

        kernel = np.ones((5, 5), np.uint8)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

        if np.count_nonzero(leaf_mask) < 0.10 * (img_np.shape[0] * img_np.shape[1]):
            return img

        masked = cv2.bitwise_and(img_np, img_np, mask=leaf_mask)
        return Image.fromarray(masked)


val_transforms = transforms.Compose([
    ColorCorrectionCLAHE(),
    BackgroundMaskingHSV(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# --- Load Trained MobileNetV2 Model ---
@st.cache_resource
def load_model(weights_path="best_potato_mobilenet.pth"):
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, len(CLASS_NAMES))
    )
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# --- CV Disease Severity Estimation ---
def calculate_disease_severity(img_pil):
    img_rgb = np.array(img_pil.resize((224, 224)))
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    green_mask = cv2.inRange(hsv, np.array([25, 35, 35]), np.array([95, 255, 255]))
    disease_mask = cv2.inRange(hsv, np.array([5, 30, 20]), np.array([25, 255, 220]))

    leaf_mask = cv2.bitwise_or(green_mask, disease_mask)
    kernel = np.ones((5, 5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

    bg_removed = cv2.bitwise_and(img_rgb, img_rgb, mask=leaf_mask)

    total_leaf_px = np.count_nonzero(leaf_mask)
    disease_px = np.count_nonzero(disease_mask)
    severity = (disease_px / total_leaf_px * 100) if total_leaf_px > 0 else 0.0

    return img_rgb, bg_removed, round(severity, 2)


# --- Explainable AI: Grad-CAM Heatmap ---
def get_gradcam_heatmap(model, img_pil, target_layer):
    gradients, activations = [], []

    f_hook = target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
    b_hook = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    tensor = val_transforms(img_pil).unsqueeze(0).to(DEVICE)
    output = model(tensor)
    pred_idx = output.argmax(dim=1).item()

    model.zero_grad()
    output[0, pred_idx].backward()

    grads = gradients[0].detach().numpy()[0]
    fmaps = activations[0].detach().numpy()[0]
    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(fmaps.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmaps[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - np.min(cam)) / (np.max(cam) + 1e-8)

    orig_np = np.array(img_pil.resize((224, 224)))
    heatmap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.55, heatmap, 0.45, 0)

    f_hook.remove()
    b_hook.remove()
    return overlay


# Load model
try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file `best_potato_mobilenet.pth` not found. Please place it in the same folder as `app.py`.")
    st.stop()

# Input Mode Selector (Camera only activates when camera option is selected)
st.markdown("**ছবি দেওয়ার মাধ্যম নির্বাচন করুন:**")
input_mode = st.radio(
    "ইনপুট মাধ্যম",
    options=["📁 ছবি আপলোড করুন", "📷 ক্যামেরা দিয়ে তুলুন"],
    horizontal=True,
    label_visibility="collapsed"
)

uploaded_img = None
if input_mode == "📁 ছবি আপলোড করুন":
    file = st.file_uploader("আলু পাতার ছবি সিলেক্ট করুন (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file is not None:
        uploaded_img = Image.open(file).convert("RGB")
else:
    cam_file = st.camera_input("পাতার ছবি তুলুন")
    if cam_file is not None:
        uploaded_img = Image.open(cam_file).convert("RGB")

# --- Prediction & Report ---
if uploaded_img is not None:
    start_time = time.time()

    with st.spinner("পাতা পরীক্ষা করা হচ্ছে..."):
        input_tensor = val_transforms(uploaded_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            conf, pred_idx = torch.max(probs, 0)

        pred_class = CLASS_NAMES[pred_idx.item()]
        info = BANGLA_DATABASE[pred_class]

        orig_img, seg_leaf, severity_pct = calculate_disease_severity(uploaded_img)
        gradcam_img = get_gradcam_heatmap(model, uploaded_img, model.features[-1])

    elapsed_time = time.time() - start_time

    st.divider()

    # Result Banner (Anchor for JS smooth scroll)
    banner_class = "result-healthy" if pred_class == "Potato___healthy" else "result-diseased"
    st.markdown(f"""
    <div id="diagnosis-result" class="result-wrapper">
        <div class="{banner_class}">
            <p class="result-label">রোগ নির্ণয়ের ফলাফল</p>
            <p class="result-title">{info['name']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key Metrics
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("নিশ্চয়তা (Confidence)", f"{conf.item() * 100:.2f}%")
    col_m2.metric("আক্রান্তের মাত্রা", "0%" if pred_class == "Potato___healthy" else f"{severity_pct}%")
    col_m3.metric("Response Time", f"{elapsed_time:.2f} sec")

    # Symptoms Card
    st.markdown(f"""
    <div class="info-card">
        <h4>রোগের লক্ষণ</h4>
        <p style="margin:0; color:#334155; line-height:1.65;">{info['symptoms']}</p>
    </div>
    """, unsafe_allow_html=True)

    # Remedy Card
    st.markdown(f"""
    <div class="info-card">
        <h4>করণীয় ও প্রতিকার</h4>
        <div class="remedy-box">{info['remedy']}</div>
        <p class="source-tag">পরামর্শের উৎস (Source): <strong>{info['source']}</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # Visual Analysis (3 Images Side-by-Side)
    st.markdown("#### কম্পিউটার ভিশন বিশ্লেষণ (CV Analysis)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(orig_img, caption="১. মূল পাতা", use_container_width=True)
    with c2:
        st.image(seg_leaf, caption=f"২. ব্যাকগ্রাউন্ড রিমুভড ({severity_pct}%)", use_container_width=True)
    with c3:
        st.image(gradcam_img, caption="৩. AI ফোকাস (Grad-CAM)", use_container_width=True)

    # Inject external JS for smooth scrolling to result
    components.html(f"<script>{load_asset('script.js')}</script>", height=0)

# Inject external Footer HTML
st.markdown(load_asset("footer.html"), unsafe_allow_html=True)