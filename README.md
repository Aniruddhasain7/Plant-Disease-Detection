# 🌿 Plant Disease Detection System

An end-to-end Deep Learning & Computer Vision application designed to identify plant leaf diseases in real-time and provide actionable treatment and maintenance advisories. Built using **MobileNetV2** transfer learning in **PyTorch** and deployed with a responsive, modern dark-themed web interface in **Streamlit**.

---

## 🌟 Key Features

- 📸 **Dual Input Modes**: Upload leaf images (`.jpg`, `.jpeg`, `.png`, `.webp`) or capture live photos using your device camera.
- 🧠 **MobileNetV2 Backbone (PyTorch)**: Pretrained `MobileNetV2` feature extractor with a custom classification head (`Dropout` + `Linear(1280, 128)` + `ReLU` + `Linear(128, 38)`) trained for 5 epochs on the 38-class PlantVillage dataset (54,306 images, ~95.03% validation accuracy).
- 🎯 **High Accuracy & Speed**: High diagnostic accuracy across 14 crops with sub-second CPU inference latency.
- 📊 **Probability Distribution**: Real-time confidence score with a top-3 diagnostic prediction breakdown.
- 💊 **Actionable Agricultural Advisories**: Tailored treatment, prevention steps, and maintenance practices for all 38 supported disease and healthy classes.
- ⚡ **Ultra-Lightweight (~9.4 MB)**: `disease_model.pth` is compact and optimized for rapid startup and low-memory environments like Streamlit Community Cloud.
- 🎨 **Modern Dark UI**: Styled with glassmorphic cards, custom badges, and smooth visual indicators for intuitive user experience.

---

## 🌿 Supported Crops & Diseases (38 Classes across 14 Crops)

| Crop | Diagnostic Classes |
| :--- | :--- |
| **🍎 Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **🫐 Blueberry** | Healthy |
| **🍒 Cherry (incl. Sour)** | Powdery Mildew, Healthy |
| **🌽 Corn (Maize)** | Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy |
| **🍇 Grape** | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy |
| **🍊 Orange** | Huanglongbing (Citrus Greening) |
| **🍑 Peach** | Bacterial Spot, Healthy |
| **🫑 Pepper (Bell)** | Bacterial Spot, Healthy |
| **🥔 Potato** | Early Blight, Late Blight, Healthy |
| **🍓 Raspberry** | Healthy |
| **🫘 Soybean** | Healthy |
| **🎃 Squash** | Powdery Mildew |
| **🍓 Strawberry** | Leaf Scorch, Healthy |
| **🍅 Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-Spotted Spider Mite), Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |

---

## 📂 Project Structure

```text
Plant-Disease-Detection/
├── app.py
├── class_indices.json
├── disease_detection_pytorch.ipynb
├── disease_model.pth
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone the Repository

```bash
git clone https://github.com/Aniruddhasain7/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create and Activate a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open your web browser and navigate to:
```
http://localhost:8501
```

---

## ☁️ Deployment on Streamlit Community Cloud

1. **Push your code to GitHub**: Make sure `app.py`, `disease_model.pth`, `class_indices.json`, and `requirements.txt` are in your repository.
2. **Open Streamlit Community Cloud**: Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
3. **Create New App**:
   - **Repository:** `YourUsername/Plant-Disease-Detection`
   - **Branch:** `main` (or `master`)
   - **Main file path:** `app.py`
4. Click **Deploy!** 🚀 The app will install the packages from `requirements.txt` and launch automatically.

---

## 🛠️ Tech Stack & Model Details

- **Language:** Python 3.10+ / 3.11
- **Deep Learning Framework:** PyTorch & Torchvision
- **Computer Vision & Image Processing:** torchvision.transforms, Pillow (PIL), NumPy
- **Web App Framework:** Streamlit
- **Model Architecture:** MobileNetV2 (ImageNet pretrained backbone) + Custom Classifier (`Dropout(0.3)` → `Linear(1280, 128)` → `ReLU` → `Dropout(0.2)` → `Linear(128, 38)`)
- **Training Setup:** 5 Epochs, Batch Size 64, Adam Optimizer (`lr=0.001`), CrossEntropyLoss, 224×224 RGB input with ImageNet normalization
