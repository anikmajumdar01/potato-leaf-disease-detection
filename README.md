# Crop Disease Diagnosis System (Potato Leaf)

A lightweight, end-to-end computer vision and deep learning web application designed for diagnosing potato leaf diseases on low-end smartphones. Developed as the final project for **CSE553 (Computer Vision)** at the **Department of Electrical and Computer Engineering, North South University**.

The system integrates classical OpenCV preprocessing (CLAHE color correction and HSV background masking) with a transfer-learned **MobileNetV2** classifier, **Grad-CAM** visual explainability, automated disease severity estimation, and localized Bangla treatment recommendations sourced from **BARI & DAE (Krishoker Janala)**.

---

## Key Features

- **Computer Vision Preprocessing Pipeline:** Applies Gaussian smoothing, LAB-space CLAHE illumination normalization, and HSV-based morphological background masking to isolate leaf tissue from complex backgrounds.
- **Lightweight Deep Learning Model:** Fine-tuned PyTorch **MobileNetV2** with class-weighted Cross-Entropy Loss to handle class imbalance, achieving fast CPU inference suitable for low-end devices.
- **Explainable AI (Grad-CAM):** Generates real-time activation heatmaps highlighting the exact diseased regions the model focuses on during diagnosis.
- **Disease Severity Estimation:** Quantifies the percentage of infected leaf area using HSV color-space segmentation.
- **Bangla Localization:** Displays disease names, symptoms, and actionable remedies in Bangla, adapted from **BARI (Bangladesh Agricultural Research Institute)** and **DAE (Krishoker Janala)**.
- **Modular Web Application:** Clean, responsive Streamlit interface built with separated HTML, CSS, and JavaScript assets, supporting both image upload and on-demand camera capture with real-time response time tracking.

---

## Dataset Summary

The model is trained and evaluated on the **Potato Leaf Diseases Dataset** sourced from **PlantVillage (Kaggle)**, consisting of 2,152 images across 3 classes:

| Crop | Class | Train Images | Test/Val Images | Total Images | Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Potato | `Potato___Early_blight` | 800 | 200 | 1,000 | PlantVillage (Kaggle) |
| Potato | `Potato___Late_blight` | 800 | 200 | 1,000 | PlantVillage (Kaggle) |
| Potato | `Potato___healthy` | 121 | 31 | 152 | PlantVillage (Kaggle) |
| **Total** | **3 Classes** | **1,721** | **431** | **2,152** | |

---

## Experimental Results

### 1. Final Model Performance (20 Epochs)
- **Test/Val Accuracy:** `100.00%`
- **Test/Val Macro F1-Score:** `1.0000`
- **Model Weights:** `best_potato_mobilenet.pth` (~8.9 MB)

### 2. CV Preprocessing Ablation Study (8 Epochs)
To validate the impact of computer vision preprocessing, three configurations were evaluated under identical training settings:

| Preprocessing Setup | Test/Val Accuracy (%) | Test/Val Macro F1 (%) |
| :--- | :---: | :---: |
| 1. Raw Baseline (No Preprocessing) | 99.54% | 98.79% |
| 2. Color Correction Only (CLAHE) | 98.61% | 97.12% |
| **3. Full CV (CLAHE + Background Masking)** | **99.77%** | **99.83%** |

---

## Project Structure

```text
potato-leaf-disease-detection/
├── assets/
│   ├── footer.html                                   # Custom website footer template
│   ├── header.html                                   # Custom website header banner
│   ├── script.js                                     # Smooth-scroll interaction script
│   └── style.css                                     # Custom styling and animations
├── app.py                                            # Main Streamlit web application
├── best_potato_mobilenet.pth                         # Trained MobileNetV2 model weights
├── crop-disease-diagnosis-system.ipynb               # Initial classification & severity estimation notebook
├── crop-disease-diagnosis-system_final-project.ipynb # Final training, evaluation, Grad-CAM & ablation notebook
├── requirements.txt                                  # Python dependencies
└── README.md                                         # Project documentation
```

---

## Installation & Usage

### 1. Clone the Repository
```bash
git clone [https://github.com/anikmajumdar01/potato-leaf-disease-detection.git](https://github.com/anikmajumdar01/potato-leaf-disease-detection.git)
cd potato-leaf-disease-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
streamlit run app.py
```
The application will open in your default browser at `http://localhost:8501`.

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision (MobileNetV2)
- **Computer Vision:** OpenCV (`opencv-python-headless`), NumPy, Pillow
- **Web Framework & Frontend:** Streamlit, HTML5, CSS3, JavaScript
- **Data Analysis & Visualization:** Pandas, Matplotlib, Seaborn, Scikit-Learn

---

## Team & Contributions

| Member | Key Contributions |
| :--- | :--- |
| **Anik Kumar Majumdar** | - Designed and implemented the end-to-end **PyTorch MobileNetV2** transfer learning architecture and class-weighted training pipeline.<br>- Engineered custom **OpenCV preprocessing modules** (`ColorCorrectionCLAHE` and `BackgroundMaskingHSV`) and conducted the **ablation study**.<br>- Implemented **Grad-CAM** visual explainability and HSV-based **disease severity estimation**.<br>- Built and integrated the modular **Streamlit web application** with separated HTML, CSS, and JavaScript assets and real-time inference tracking. |
| **Tirtho Mojumdar** | - Curated, structured, and verified the **PlantVillage Potato Leaf Diseases** dataset splits (`train`/`val`) for consistent evaluation.<br>- Performed dataset summary and **class distribution analysis** to identify class imbalance across disease categories.<br>- Assisted with **data augmentation** configuration (`RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`) and training validation.<br>- Generated and analyzed model evaluation outputs, including the **Confusion Matrix**, **Classification Report**, and **Learning Curves**. |
| **Shatabdi Biswas** | - Researched and compiled the **Bangla localization database** covering disease names, visual symptoms, and actionable remedies.<br>- Verified agricultural treatment guidelines and integrated authoritative references from **BARI & DAE (Krishoker Janala)**.<br>- Conducted end-to-end **UI/UX testing** across both image upload and live camera capture modes to validate usability.<br>- Evaluated **inference latency** and Bangla text rendering across varying image resolutions and mobile viewports to ensure low-end smartphone compatibility. |

---

## Future Scope
- Expand the diagnostic pipeline to include additional local crops (e.g., Rice and Bitter Gourd) with real-world field imagery.

---

## Course Information

- **Course:** CSE553/CSE468  (Computer Vision)
- **Department:** Department of Electrical and Computer Engineering (ECE)
- **Institution:** North South University (NSU)