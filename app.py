import os
import json
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        letter-spacing: -0.01em;
    }

    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }

    .stApp {
        background-color: #000000;
        background-image: 
            radial-gradient(circle at 50% 0%, rgba(16, 185, 129, 0.12) 0%, transparent 45%),
            radial-gradient(circle at 80% 80%, rgba(5, 150, 105, 0.05) 0%, transparent 35%);
        color: #ffffff;
    }

    .header-box {
        text-align: center;
        background: #080808;
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 20px;
        padding: 2rem 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 0 25px rgba(0, 0, 0, 0.9), 0 0 15px rgba(16, 185, 129, 0.08);
    }

    .header-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.8);
        color: #34d399;
        padding: 4px 14px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.8rem;
    }

    .header-title,
    h1.header-title,
    .stMarkdown h1.header-title,
    [data-testid="stMarkdownContainer"] h1.header-title {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        color: #ffffff !important;
        margin: 0 0 0.4rem 0 !important;
        line-height: 1.2 !important;
    }
    
    .header-title span,
    h1.header-title span,
    .stMarkdown h1.header-title span,
    [data-testid="stMarkdownContainer"] h1.header-title span {
        color: #10b981 !important;
    }

    .header-subtitle,
    [data-testid="stMarkdownContainer"] .header-subtitle {
        color: #a1a1aa !important;
        font-size: 0.95rem !important;
        margin: 0 auto !important;
        max-width: 500px !important;
        line-height: 1.5 !important;
    }

    .glass-card {
        background: #0a0a0a;
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.8);
    }

    .badge-healthy {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 5px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.85rem;
    }

    .badge-diseased {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 5px 14px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.85rem;
    }

    .crop-pill {
        background: #141414;
        border: 1px solid rgba(255, 255, 255, 0.08);
        color: #d4d4d8;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: #34d399;
    }

    .advisory-item {
        background: #080808;
        border-left: 3px solid #10b981;
        border-top: 1px solid rgba(255, 255, 255, 0.04);
        border-right: 1px solid rgba(255, 255, 255, 0.04);
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        padding: 0.75rem 0.9rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.4rem;
        color: #d4d4d8;
        font-size: 0.88rem;
        line-height: 1.45;
    }

    .stButton>button {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%) !important;
        color: #ffffff !important;
        border: 1px solid #10b981 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        padding: 0.5rem 1rem !important;
    }

    [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInput"] {
        background: #080808 !important;
        border: 2px dashed rgba(16, 185, 129, 0.3) !important;
        border-radius: 14px !important;
        padding: 1.25rem !important;
    }

    [data-testid="stFileUploader"] section:hover,
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #10b981 !important;
        background: #0d0d0d !important;
    }

    [data-testid="stFileUploader"] button {
        background: #141414 !important;
        color: #ffffff !important;
        border: 1px solid rgba(16, 185, 129, 0.4) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    [data-testid="stFileUploader"] button:hover {
        border-color: #10b981 !important;
        background: rgba(16, 185, 129, 0.15) !important;
        color: #34d399 !important;
    }

    [data-testid="stCameraInput"] {
        background: #080808 !important;
        border: 1px solid rgba(16, 185, 129, 0.25) !important;
        border-radius: 16px !important;
        padding: 1rem !important;
    }

    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
        margin: 1rem 0;
    }

    [data-testid="stImage"] img {
        max-width: 260px !important;
        max-height: 260px !important;
        object-fit: cover !important;
        border-radius: 14px !important;
        border: 1px solid rgba(16, 185, 129, 0.3) !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.7) !important;
    }

    .prob-bar-container {
        margin-bottom: 0.65rem;
    }
    
    .prob-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        margin-bottom: 0.25rem;
        color: #e4e4e7;
    }
    
    .prob-bar-bg {
        width: 100%;
        height: 7px;
        background: #141414;
        border-radius: 9999px;
        overflow: hidden;
    }
    
    .prob-bar-fill {
        height: 100%;
        border-radius: 9999px;
        background: linear-gradient(90deg, #059669 0%, #10b981 50%, #34d399 100%);
    }

    [data-testid="stRadio"] {
        margin-bottom: 1.25rem;
    }

    [data-testid="stRadio"] > label,
    [data-testid="stRadio"] [data-testid="stWidgetLabel"] {
        display: none !important;
    }
    
    [data-testid="stRadio"] div[role="radiogroup"],
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] {
        display: flex !important;
        flex-direction: row !important;
        gap: 10px !important;
        background: #080808 !important;
        padding: 6px !important;
        border-radius: 12px !important;
        border: 1px solid rgba(16, 185, 129, 0.25) !important;
        width: 100% !important;
        justify-content: center !important;
        align-items: center !important;
    }

    [data-testid="stRadio"] div[role="radiogroup"] label,
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] label {
        background: #141414 !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 8px !important;
        color: #a1a1aa !important;
        padding: 8px 18px !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
        margin: 0 !important;
        flex: 1 !important;
        text-align: center !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        white-space: nowrap !important;
        min-width: 0 !important;
    }

    [data-testid="stRadio"] div[role="radiogroup"] label:hover,
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] label:hover {
        color: #ffffff !important;
        border-color: rgba(16, 185, 129, 0.5) !important;
        background: rgba(255, 255, 255, 0.06) !important;
    }

    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked),
    [data-testid="stRadio"] div[role="radiogroup"] label[data-checked="true"],
    [data-testid="stRadio"] div[role="radiogroup"] label:has([aria-checked="true"]),
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] label:has(input:checked) {
        background: rgba(16, 185, 129, 0.18) !important;
        border: 1px solid #10b981 !important;
        color: #34d399 !important;
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.25) !important;
    }

    [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child:not([data-testid="stMarkdownContainer"]),
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] label > div:first-child:not([data-testid="stMarkdownContainer"]),
    [data-testid="stRadio"] input[type="radio"],
    [data-testid="stRadio"] svg {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        opacity: 0 !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }

    [data-testid="stRadio"] [data-testid="stMarkdownContainer"],
    [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stRadio"] div[role="radiogroup"] label p,
    [data-testid="stRadio"] div[data-testid="stRadioGroup"] label p {
        display: block !important;
        visibility: visible !important;
        opacity: 1 !important;
        color: inherit !important;
        font-weight: 600 !important;
        margin: 0 !important;
        font-size: 0.92rem !important;
        white-space: nowrap !important;
    }
</style>
""", unsafe_allow_html=True)

DISEASE_DETAILS = {
    "Apple___Apple_scab": {
        "title": "Apple — Apple Scab",
        "crop": "Apple",
        "status": "Diseased",
        "symptoms": "Olive-green to dark brown velvety lesions on leaves and fruit.",
        "tips": [
            "Apply protectant fungicides like Captan or Myclobutanil from bud break through early summer.",
            "Rake and destroy fallen leaves in autumn to eliminate overwintering fungal spores.",
            "Prune trees annually to open the canopy and speed up leaf drying.",
            "Plant scab-resistant apple cultivars when establishing new trees."
        ]
    },
    "Apple___Black_rot": {
        "title": "Apple — Black Rot",
        "crop": "Apple",
        "status": "Diseased",
        "symptoms": "Purple-bordered 'frogeye' leaf spots and firm dark rot on fruit.",
        "tips": [
            "Prune out dead wood, cankers, and mummified fruit during dormancy.",
            "Apply recommended fungicides (Captan or thiophanate-methyl) during early season growth.",
            "Remove nearby brush piles or wild apple/crabapple hosts.",
            "Avoid mechanical injury to bark and developing fruit."
        ]
    },
    "Apple___Cedar_apple_rust": {
        "title": "Apple — Cedar Apple Rust",
        "crop": "Apple",
        "status": "Diseased",
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces with tiny black specks.",
        "tips": [
            "Apply fungicides such as Myclobutanil or Mancozeb at pink-bud to petal-fall stages.",
            "Remove galls from nearby eastern red cedar or juniper trees in late winter.",
            "Avoid planting susceptible apple varieties near cedar trees.",
            "Choose rust-resistant apple cultivars where feasible."
        ]
    },
    "Apple___healthy": {
        "title": "Apple — Healthy",
        "crop": "Apple",
        "status": "Healthy",
        "symptoms": "Deep green, unblemished leaves with strong seasonal shoot growth.",
        "tips": [
            "Maintain annual dormant pruning to preserve airflow and sunlight penetration.",
            "Water deeply during dry periods and mulch around the root zone.",
            "Monitor regularly for early signs of pests or fungal spotting."
        ]
    },
    "Blueberry___healthy": {
        "title": "Blueberry — Healthy",
        "crop": "Blueberry",
        "status": "Healthy",
        "symptoms": "Clean, vibrant green leaves with no scorching, spots, or curling.",
        "tips": [
            "Maintain acidic soil (pH 4.5-5.5) with pine bark mulch or sulfur amendments as needed.",
            "Provide consistent moisture with drip irrigation to protect shallow roots.",
            "Prune older canes annually to encourage vigorous new fruiting wood."
        ]
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "title": "Cherry — Powdery Mildew",
        "crop": "Cherry",
        "status": "Diseased",
        "symptoms": "White powdery fungal growth on young leaves accompanied by upward curling.",
        "tips": [
            "Apply sulfur, potassium bicarbonate, or targeted fungicides at early symptom onset.",
            "Prune dense canopy growth to improve air circulation and reduce humidity.",
            "Avoid excessive nitrogen fertilization that drives susceptible succulent shoots.",
            "Remove and destroy heavily infected shoot tips after harvest."
        ]
    },
    "Cherry_(including_sour)___healthy": {
        "title": "Cherry — Healthy",
        "crop": "Cherry",
        "status": "Healthy",
        "symptoms": "Smooth, glossy green leaves with uniform color and healthy shoots.",
        "tips": [
            "Ensure well-drained soil and avoid waterlogging around the trunk.",
            "Prune in late winter or after harvest to maintain an open canopy.",
            "Apply balanced fertilization based on annual soil tests."
        ]
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "title": "Corn — Gray Leaf Spot",
        "crop": "Corn (Maize)",
        "status": "Diseased",
        "symptoms": "Rectangular, tan-to-gray lesions bounded by leaf veins.",
        "tips": [
            "Rotate corn with non-host crops like soybeans or small grains for 1-2 years.",
            "Select hybrids with strong genetic resistance to Gray Leaf Spot.",
            "Incorporate or manage crop residue after harvest to reduce inoculum.",
            "Apply foliar fungicides (strobilurins or triazoles) if disease threatens upper leaves before tasseling."
        ]
    },
    "Corn_(maize)___Common_rust_": {
        "title": "Corn — Common Rust",
        "crop": "Corn (Maize)",
        "status": "Diseased",
        "symptoms": "Cinnamon-brown, powdery pustules scattered on both upper and lower leaf surfaces.",
        "tips": [
            "Plant rust-resistant corn hybrids as the primary management strategy.",
            "Scout fields early; fungicides are usually needed only on susceptible sweet corn or seed corn.",
            "Maintain balanced plant nutrition and avoid overly late planting dates."
        ]
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "title": "Corn — Northern Leaf Blight",
        "crop": "Corn (Maize)",
        "status": "Diseased",
        "symptoms": "Long, elliptical, grayish-green to tan 'cigar-shaped' lesions on leaves.",
        "tips": [
            "Plant resistant hybrids with polygenic or Ht-gene resistance.",
            "Rotate away from continuous corn and manage infested surface residue.",
            "Apply foliar fungicides at tasseling to silking if lesions appear on upper leaves."
        ]
    },
    "Corn_(maize)___healthy": {
        "title": "Corn — Healthy",
        "crop": "Corn (Maize)",
        "status": "Healthy",
        "symptoms": "Broad, dark green leaves with no necrotic lesions or pustules.",
        "tips": [
            "Maintain adequate nitrogen and potassium availability through key growth stages.",
            "Keep fields weed-free during early establishment to minimize competition.",
            "Irrigate consistently during silking and grain fill if rainfall is insufficient."
        ]
    },
    "Grape___Black_rot": {
        "title": "Grape — Black Rot",
        "crop": "Grape",
        "status": "Diseased",
        "symptoms": "Reddish-brown circular leaf spots with black borders and tiny black fruiting bodies.",
        "tips": [
            "Remove mummified berries and infected tendrils during winter pruning.",
            "Apply protectant fungicides (Mancozeb, Captan, or Myclobutanil) from shoot growth through veraison.",
            "Train and prune vines for open canopy airflow and rapid drying.",
            "Keep weeds down beneath the trellis to lower canopy humidity."
        ]
    },
    "Grape___Esca_(Black_Measles)": {
        "title": "Grape — Esca (Black Measles)",
        "crop": "Grape",
        "status": "Diseased",
        "symptoms": "Interveinal 'tiger-stripe' yellowing or reddening that dries into necrotic bands.",
        "tips": [
            "Prune during dry weather and protect large pruning wounds with wound sealants or biologicals.",
            "Remove and burn dead cordons or severely declined vines to limit spore spread.",
            "Avoid stressing vines through drought or over-cropping.",
            "Mark symptomatic vines during summer for targeted dormant management."
        ]
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "title": "Grape — Leaf Blight (Isariopsis Leaf Spot)",
        "crop": "Grape",
        "status": "Diseased",
        "symptoms": "Irregular dark brown to reddish spots that coalesce and cause premature defoliation.",
        "tips": [
            "Apply copper-based or broad-spectrum protectant fungicides following label intervals.",
            "Improve canopy ventilation via shoot positioning and leaf pulling.",
            "Collect and destroy fallen infected leaves after harvest.",
            "Avoid overhead irrigation late in the day."
        ]
    },
    "Grape___healthy": {
        "title": "Grape — Healthy",
        "crop": "Grape",
        "status": "Healthy",
        "symptoms": "Crisp, uniformly green grapevine foliage without spotting or scorching.",
        "tips": [
            "Maintain balanced trellis pruning and shoot thinning for sunlight exposure.",
            "Water deeply during dry spells while avoiding soggy soil.",
            "Scout weekly for early signs of mildew or rot during humid periods."
        ]
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "title": "Orange — Huanglongbing (Citrus Greening)",
        "crop": "Orange",
        "status": "Diseased",
        "symptoms": "Asymmetrical blotchy yellow mottling across leaf veins and stunted shoots.",
        "tips": [
            "Control Asian citrus psyllid vectors promptly with approved insecticides or horticultural oils.",
            "Remove and destroy confirmed infected trees to protect neighboring citrus.",
            "Always plant certified disease-free nursery stock.",
            "Consult local agricultural extension services for regional quarantine guidance."
        ]
    },
    "Peach___Bacterial_spot": {
        "title": "Peach — Bacterial Spot",
        "crop": "Peach",
        "status": "Diseased",
        "symptoms": "Small angular purplish-brown spots that drop out, leaving a 'shot-hole' appearance.",
        "tips": [
            "Apply dormant copper sprays before bud swell and bactericides during early leaf growth.",
            "Avoid planting susceptible peach cultivars in windy, sandy sites.",
            "Maintain balanced fertilization without excess nitrogen.",
            "Prune to keep the tree canopy open and quick-drying."
        ]
    },
    "Peach___healthy": {
        "title": "Peach — Healthy",
        "crop": "Peach",
        "status": "Healthy",
        "symptoms": "Long, clean lance-shaped green leaves free of shot-hole lesions.",
        "tips": [
            "Prune annually to an open-center shape for sunlight and air movement.",
            "Thin excess fruit early in the season for better size and tree vigor.",
            "Apply dormant oil/copper preventatively when appropriate for your region."
        ]
    },
    "Pepper,_bell___Bacterial_spot": {
        "title": "Bell Pepper — Bacterial Spot",
        "crop": "Bell Pepper",
        "status": "Diseased",
        "symptoms": "Water-soaked lesions on leaves turning dark brown with yellow halos.",
        "tips": [
            "Apply copper-based bactericides early in the disease cycle.",
            "Remove and safely destroy infected plant foliage.",
            "Avoid overhead watering to keep leaf surfaces dry.",
            "Rotate crops for at least 2 years with non-solanaceous crops."
        ]
    },
    "Pepper,_bell___healthy": {
        "title": "Bell Pepper — Healthy",
        "crop": "Bell Pepper",
        "status": "Healthy",
        "symptoms": "Vibrant, uniform green foliage with no spotting or discoloration.",
        "tips": [
            "Maintain regular watering directly at the base of the plant.",
            "Ensure 6-8 hours of direct daily sunlight.",
            "Apply balanced fertilizer during flowering and fruit set."
        ]
    },
    "Potato___Early_blight": {
        "title": "Potato — Early Blight",
        "crop": "Potato",
        "status": "Diseased",
        "symptoms": "Target-board concentric dark brown rings on mature leaves.",
        "tips": [
            "Apply protectant fungicides like Mancozeb or copper sprays.",
            "Prune infected lower leaves to increase airflow.",
            "Mulch around plants to prevent soil splashing onto foliage.",
            "Maintain crop rotation."
        ]
    },
    "Potato___Late_blight": {
        "title": "Potato — Late Blight",
        "crop": "Potato",
        "status": "Diseased",
        "symptoms": "Large, dark water-soaked patches on leaves with white fungal growth underneath.",
        "tips": [
            "Apply systemic fungicides (e.g., Metalaxyl or Dimethomorph).",
            "Promptly destroy severely affected plants to stop spreading.",
            "Avoid overhead irrigation and ensure good soil drainage.",
            "Use certified disease-free seed tubers."
        ]
    },
    "Potato___healthy": {
        "title": "Potato — Healthy",
        "crop": "Potato",
        "status": "Healthy",
        "symptoms": "Robust green foliage with clean, vigorous leaf growth.",
        "tips": [
            "Hill soil around growing stems regularly.",
            "Water deeply once or twice a week without waterlogging.",
            "Regularly monitor foliage for early pest symptoms."
        ]
    },
    "Raspberry___healthy": {
        "title": "Raspberry — Healthy",
        "crop": "Raspberry",
        "status": "Healthy",
        "symptoms": "Deep green compound leaves with clean margins and sturdy canes.",
        "tips": [
            "Prune out spent floricanes immediately after harvest.",
            "Trellis canes to keep foliage off damp soil and improve airflow.",
            "Water at the root zone and mulch to conserve soil moisture."
        ]
    },
    "Soybean___healthy": {
        "title": "Soybean — Healthy",
        "crop": "Soybean",
        "status": "Healthy",
        "symptoms": "Uniformly green trifoliate leaves with no chlorosis, rust, or necrotic lesions.",
        "tips": [
            "Rotate crops with corn or small grains to break pest and disease cycles.",
            "Ensure proper row spacing and drainage to prevent root and foliar stress.",
            "Monitor regularly during pod fill for insects and late-season diseases."
        ]
    },
    "Squash___Powdery_mildew": {
        "title": "Squash — Powdery Mildew",
        "crop": "Squash",
        "status": "Diseased",
        "symptoms": "White, talcum-like fungal patches spreading across upper and lower leaf surfaces.",
        "tips": [
            "Apply sulfur, neem oil, potassium bicarbonate, or targeted fungicides at first sign.",
            "Space vines generously and remove severely shaded older leaves for airflow.",
            "Water at the base early in the day rather than wetting foliage.",
            "Choose powdery-mildew-resistant squash varieties for future plantings."
        ]
    },
    "Strawberry___Leaf_scorch": {
        "title": "Strawberry — Leaf Scorch",
        "crop": "Strawberry",
        "status": "Diseased",
        "symptoms": "Numerous irregular purplish-red blotches that merge, giving leaves a scorched look.",
        "tips": [
            "Remove and destroy severely infected leaves and renovate beds after harvest.",
            "Apply recommended protectant fungicides during wet spring weather.",
            "Use drip irrigation and straw mulch to avoid splashing spores.",
            "Plant disease-free runners in well-drained beds with full sun."
        ]
    },
    "Strawberry___healthy": {
        "title": "Strawberry — Healthy",
        "crop": "Strawberry",
        "status": "Healthy",
        "symptoms": "Lush green serrated leaves free of purple spotting or edge scorching.",
        "tips": [
            "Keep clean straw mulch under plants to protect fruit and foliage from soil.",
            "Water consistently at the crown base without wetting the leaves.",
            "Remove old dead leaves and excess runners periodically for airflow."
        ]
    },
    "Tomato___Bacterial_spot": {
        "title": "Tomato — Bacterial Spot",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Small, greasy dark brown spots with yellow halos on foliage.",
        "tips": [
            "Use copper sprays combined with Mancozeb for protection.",
            "Sanitize pruning shears between each plant.",
            "Use drip irrigation rather than overhead sprinklers.",
            "Clean up and remove crop debris after harvest."
        ]
    },
    "Tomato___Early_blight": {
        "title": "Tomato — Early Blight",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Concentric bullseye rings on lower leaves, surrounded by yellow halos.",
        "tips": [
            "Spray with bio-fungicides or Chlorothalonil / Azoxystrobin.",
            "Stake and prune lower leaves to promote good airflow.",
            "Add mulch to prevent fungal spores in soil from reaching leaves.",
            "Water at the base early in the morning."
        ]
    },
    "Tomato___Late_blight": {
        "title": "Tomato — Late Blight",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Irregular dark greenish-black water-soaked lesions that rot rapidly.",
        "tips": [
            "Apply copper or systemic fungicides immediately upon detection.",
            "Remove infected foliage promptly on dry days.",
            "Space plants adequately to encourage sunlight and wind flow.",
            "Do not compost infected plant parts."
        ]
    },
    "Tomato___Leaf_Mold": {
        "title": "Tomato — Leaf Mold",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Pale yellow patches on leaf tops with velvety olive mold underneath.",
        "tips": [
            "Improve greenhouse ventilation and lower humidity levels.",
            "Apply copper-based fungicides or sulfur dusts.",
            "Space plants well to promote rapid leaf drying.",
            "Sanitize garden tools and stakes regularly."
        ]
    },
    "Tomato___Septoria_leaf_spot": {
        "title": "Tomato — Septoria Leaf Spot",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Tiny circular spots with dark brown margins and grey-white centers.",
        "tips": [
            "Remove infected lower leaves to limit upward spread.",
            "Apply organic copper fungicide or Chlorothalonil every 7-10 days.",
            "Mulch soil around plants to prevent splashing.",
            "Practice crop rotation with non-solanaceous crops."
        ]
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "title": "Tomato — Two-Spotted Spider Mite",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Fine yellow stippling on leaf surface with delicate webbing underneath.",
        "tips": [
            "Spray with Neem oil, insecticidal soap, or horticultural oils.",
            "Spray water on leaf undersides to dislodge spider mites.",
            "Keep plants well-hydrated during hot, dry weather.",
            "Introduce beneficial predatory mites if available."
        ]
    },
    "Tomato___Target_Spot": {
        "title": "Tomato — Target Spot",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Circular brown lesions with concentric zonation on foliage and fruit.",
        "tips": [
            "Apply recommended fungicides (Chlorothalonil or Mancozeb).",
            "Prune lower leaves to improve airflow around the base.",
            "Avoid overhead watering and avoid excess nitrogen fertilizer."
        ]
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "title": "Tomato — Yellow Leaf Curl Virus",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Severe upward leaf curling, yellowed margins, and stunted growth.",
        "tips": [
            "Control whitefly vectors using yellow sticky traps and neem oil.",
            "Remove and safely dispose of infected plants.",
            "Use fine insect netting in nursery beds.",
            "Choose virus-resistant tomato varieties for future planting."
        ]
    },
    "Tomato___Tomato_mosaic_virus": {
        "title": "Tomato — Mosaic Virus",
        "crop": "Tomato",
        "status": "Diseased",
        "symptoms": "Mottled dark and light green mosaic patterns with distorted leaves.",
        "tips": [
            "Remove and destroy infected plants (no chemical cure available).",
            "Disinfect hands and tools with a 10% bleach solution.",
            "Avoid smoking or handling tobacco near tomato plants.",
            "Always use certified virus-free seeds."
        ]
    },
    "Tomato___healthy": {
        "title": "Tomato — Healthy",
        "crop": "Tomato",
        "status": "Healthy",
        "symptoms": "Clean, vigorous dark green leaves with strong plant structure.",
        "tips": [
            "Water consistently at soil level (1-2 inches per week).",
            "Provide sturdy staking or caging support.",
            "Feed with balanced potassium/calcium fertilizer for healthy growth."
        ]
    }
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "disease_model.pth")
CLASSES_PATH = os.path.join(BASE_DIR, "class_indices.json")

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_data
def load_class_indices():
    if not os.path.exists(CLASSES_PATH):
        return {}
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not data:
        return {}
    first_key = next(iter(data))
    if str(first_key).isdigit():
        return {int(k): v for k, v in data.items()}
    return {int(v): k for k, v in data.items()}


@st.cache_resource
def load_prediction_model(num_classes: int):
    if not os.path.exists(MODEL_PATH) or num_classes <= 0:
        return None
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )
    state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image(image: Image.Image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    return VAL_TRANSFORM(image).unsqueeze(0)


def predict(model, class_indices, image: Image.Image):
    input_tensor = preprocess_image(image)
    with torch.no_grad():
        logits = model(input_tensor)
        predictions = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_idx = int(np.argmax(predictions))
    top_class_key = class_indices.get(top_idx, f"Class {top_idx}")
    top_confidence = float(predictions[top_idx])

    top_3_indices = np.argsort(predictions)[::-1][:3]
    top_3 = []
    for idx in top_3_indices:
        c_name = class_indices.get(int(idx), f"Class {idx}")
        info = DISEASE_DETAILS.get(c_name, {})
        title = info.get("title", c_name.replace("___", " — ").replace("_", " "))
        top_3.append({
            "name": title,
            "confidence": float(predictions[idx]) * 100
        })

    return top_class_key, top_confidence, top_3


class_indices = load_class_indices()
model = load_prediction_model(len(class_indices))

st.markdown("""
<div class="header-box">
    <div class="header-badge">AI Diagnostic System</div>
    <h1 class="header-title" style="font-family: 'Outfit', sans-serif !important; font-size: 2.3rem !important; font-weight: 800 !important; color: #ffffff !important; margin: 0 0 0.4rem 0 !important; line-height: 1.2 !important;">Plant Disease <span style="color: #10b981 !important;">Detection</span></h1>
    <p class="header-subtitle" style="color: #a1a1aa !important; font-size: 0.95rem !important; margin: 0 auto !important; max-width: 500px !important; line-height: 1.5 !important;">Upload or capture a leaf photo for instant deep learning analysis and treatment guidance.</p>
</div>
""", unsafe_allow_html=True)

if model is None or not class_indices:
    st.error("⚠️ Model file (`disease_model.pth`) or `class_indices.json` not found in workspace.")
    st.stop()

input_mode = st.radio(
    "Choose Input Method",
    ["📁 Upload Image", "📷 Camera Capture"],
    horizontal=True,
    label_visibility="collapsed"
)

uploaded_file = None
if input_mode == "📁 Upload Image":
    uploaded_file = st.file_uploader(
        "Upload leaf photo (JPG, PNG, JPEG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader"
    )
elif input_mode == "📷 Camera Capture":
    camera_file = st.camera_input("Capture leaf photo", key="camera")
    if camera_file is not None:
        uploaded_file = camera_file

if uploaded_file is not None:
    active_image = Image.open(uploaded_file)
    st.image(active_image, caption="Input Leaf", width=260)
    
    with st.spinner("Analyzing with Neural Network..."):
        raw_class, confidence, top_3 = predict(model, class_indices, active_image)
        details = DISEASE_DETAILS.get(raw_class, {
            "title": raw_class.replace("___", " — ").replace("_", " "),
            "crop": "Plant",
            "status": "Healthy" if "healthy" in raw_class.lower() else "Diseased",
            "symptoms": "No visible symptoms.",
            "tips": ["Monitor plant health regularly."]
        })
        
        conf_percent = confidence * 100
        is_healthy = details["status"] == "Healthy"
        status_html = f'<div class="badge-healthy">🟢 {details["status"]}</div>' if is_healthy else f'<div class="badge-diseased">🔴 {details["status"]}</div>'
        
        st.markdown(f"""
        <div class="glass-card">
            <div style="display: flex; justify-content: flex-end; align-items: center; margin-bottom: 0.8rem;">
                {status_html}
            </div>
            <h2 style="font-size: 1.6rem; margin: 0 0 0.7rem 0; color: {'#34d399' if is_healthy else '#f87171'};">
                {details['title']}
            </h2>
            <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.3rem;">
                <span style="color: #a1a1aa; font-size: 0.85rem;">Confidence Score</span>
                <span class="metric-value">{conf_percent:.1f}%</span>
            </div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width: {min(conf_percent, 100):.1f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"**{'🌱 Maintenance Advisory:' if is_healthy else '💊 Treatment & Prevention:'}**")
        for tip in details["tips"]:
            st.markdown(f'<div class="advisory-item">✓ {tip}</div>', unsafe_allow_html=True)
            
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### 📊 Probability Breakdown")
        for item in top_3:
            st.markdown(f"""
            <div class="prob-bar-container">
                <div class="prob-label">
                    <span>{item['name']}</span>
                    <span style="font-weight: 700; color: #34d399;">{item['confidence']:.1f}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width: {item['confidence']:.1f}%;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="glass-card" style="text-align: center; padding: 2.5rem 1.5rem;">
        <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">🌿</div>
        <h3 style="color: #ffffff; margin-bottom: 0.4rem;">No Leaf Selected</h3>
        <p style="color: #a1a1aa; font-size: 0.9rem; margin: 0 auto; max-width: 320px;">
            Upload or capture a leaf photo above to view diagnosis.
        </p>
    </div>
    """, unsafe_allow_html=True)
