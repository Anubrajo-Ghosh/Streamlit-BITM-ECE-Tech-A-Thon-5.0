import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
from PIL import Image, ImageEnhance
import datetime
import sqlite3
import os

# ---------------------------------------------------------
# 0. Persistent History (SQLite)
# ---------------------------------------------------------
DB_PATH = "history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            result TEXT,
            confidence TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_prediction(filename, result, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO history (filename, result, confidence, timestamp) VALUES (?, ?, ?, ?)",
        (filename, result, confidence, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

def get_history(limit=50):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT filename, result, confidence, timestamp FROM history ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return [
        {"File": r[0], "Result": r[1], "Confidence": r[2], "Time": r[3]}
        for r in rows
    ]

def clear_history():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()

init_db()

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Crop Disease Detector",
    page_icon="🌱",
    layout="wide"
)

if 'last_uploaded' not in st.session_state:
    st.session_state.last_uploaded = None

# ---------------------------------------------------------
# 2. Disease Mapping & Severity Data
# ---------------------------------------------------------
CLASSES = ['Potato Early Blight', 'Potato Late Blight', 'Potato Healthy']

SEVERITY = {
    'Potato Early Blight': {'level': 'Moderate Alert 🟡', 'color': 'orange'},
    'Potato Late Blight': {'level': 'Critical Action Required 🔴', 'color': 'red'},
    'Potato Healthy': {'level': 'Healthy / Low Risk 🟢', 'color': 'green'}
}

REMEDIES = {
    "English": {
        'Potato Early Blight': 'Apply copper-based fungicides. Prune affected bottom leaves to improve airflow.',
        'Potato Late Blight': 'Apply systemic fungicides immediately. Avoid overhead watering and ensure drainage.',
        'Potato Healthy': 'Plant is healthy! Maintain regular watering and monitor periodically.'
    },
    "Hindi (हिंदी)": {
        'Potato Early Blight': 'कॉपर-आधारित कवकनाशी का प्रयोग करें। हवा का प्रवाह सुधारने के लिए निचले पत्तों को काट दें।',
        'Potato Late Blight': 'तुरंत सिस्टमिक कवकनाशी का छिड़काव करें। ऊपर से सिंचाई करने से बचें।',
        'Potato Healthy': 'पौधा पूरी तरह स्वस्थ है! नियमित सिंचाई बनाए रखें।'
    }
}

# ---------------------------------------------------------
# 3. Model Loading
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.load_state_dict(torch.load("crop_disease_model.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

try:
    model = load_model()
except Exception:
    st.error("Model file 'crop_disease_model.pth' not found. Please place it in the working folder.")
    st.stop()

# ---------------------------------------------------------
# 4. Sidebar Controls & Session History
# ---------------------------------------------------------
st.sidebar.title("⚙️ App Controls")
selected_lang = st.sidebar.selectbox("Language / भाषा", ["English", "Hindi (हिंदी)"])

st.sidebar.markdown("---")
st.sidebar.title("📋 Upload History")

history_records = get_history()
if history_records:
    st.sidebar.table(history_records)
    if st.sidebar.button("🗑️ Clear History"):
        clear_history()
        st.rerun()
else:
    st.sidebar.info("No records logged yet.")

# ---------------------------------------------------------
# 5. Main UI Layout (2-Column Dashboard)
# ---------------------------------------------------------
st.title("🌱 AI Crop Health & Disease Diagnostic Portal")
st.caption("Empowering farmers with instant computer vision diagnosis and treatment guidelines.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Upload Leaf Image")
    uploaded_file = st.file_uploader("Choose a leaf JPG/PNG photo...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Leaf Preview", use_container_width=True)

with col2:
    if uploaded_file is not None:
        st.subheader("2. Real-Time Diagnosis")

        # Inference Pipeline
        try:
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            tensor_img = transform(image).unsqueeze(0)

            with torch.no_grad():
                outputs = model(tensor_img)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

            top_prob, top_cat = torch.topk(probabilities, k=min(3, len(CLASSES)))
            top_class = CLASSES[top_cat[0]]
            confidence = top_prob[0].item() * 100
        except Exception as e:
            st.error(f"Couldn't analyze this image ({e}). Please try a clearer leaf photo.")
            st.stop()

        # Update History (persisted to SQLite)
        if st.session_state.last_uploaded != uploaded_file.name:
            log_prediction(uploaded_file.name, top_class, f"{confidence:.1f}%")
            st.session_state.last_uploaded = uploaded_file.name

        # Low-confidence warning
        if confidence < 60:
            st.warning("⚠️ Low confidence prediction — try a clearer, well-lit close-up of the leaf.")

        # Display Diagnostic Output
        st.metric(label="Primary Classification", value=top_class, delta=f"{confidence:.1f}% Confidence")
        
        # Risk Severity Badge
        sev_info = SEVERITY.get(top_class, {'level': 'Unknown', 'color': 'gray'})
        st.markdown(f"**Risk Severity:** `{sev_info['level']}`")

        # Multilingual Action Tip
        remedy_text = REMEDIES[selected_lang].get(top_class, "No tip available.")
        st.info(f"**Action Plan:** {remedy_text}")

        # Top Confidence Metrics
        st.markdown("---")
        st.write("**Top Probabilities:**")
        for i in range(len(top_prob)):
            p = top_prob[i].item() * 100
            st.write(f"- {CLASSES[top_cat[i]]}: {p:.1f}%")
            st.progress(p / 100)

        # ---------------------------------------------------------
        # Standout Feature: Downloadable Diagnostic Report
        # ---------------------------------------------------------
        report_text = f"""========================================
CROP DISEASE DIAGNOSTIC REPORT
========================================
Date/Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
File Analyzed: {uploaded_file.name}

DIAGNOSIS RESULTS:
- Identified Condition: {top_class}
- Confidence Score: {confidence:.2f}%
- Severity Status: {sev_info['level']}

RECOMMENDED REMEDY:
{remedy_text}
========================================

Team Binary Biologists

- Anubrajo Ghosh
- Prabrisha Basu

2nd Year B.Sc. (Honours) Microbiology
Postgraduate and Research Department of Microbiology
St. Xavier's College (Autonomous), Kolkata

Built for BITM ECE Tech-A-Thon — Agro-Tech Problem Statement 1.
"""
        st.download_button(
            label="📄 Download Official Diagnostic Report (.txt)",
            data=report_text,
            file_name=f"Report_{top_class.replace(' ', '_')}.txt",
            mime="text/plain"
        )
    else:
        st.info("Upload a leaf image on the left to display automated AI analysis.")