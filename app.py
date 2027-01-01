import hashlib
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

CHECKPOINT_PATH = Path("potato_model.pth")
CLASSES_PATH = Path("classes.json")
DB_PATH = Path("history.db")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOW_CONFIDENCE = 70.0  # percent; tune on real field photos
SEVERITY = {"healthy": "🟢 Healthy", "early_blight": "🟡 Moderate", "late_blight": "🔴 Critical"}


def normalize_label_key(label: str) -> str:
    cleaned = re.sub(r"[_\s]+", "_", label.strip().lower())
    cleaned = cleaned.replace("potato_", "", 1) if cleaned.startswith("potato_") else cleaned
    return cleaned


REMEDIES = {
    "early_blight": {
        "en": "Remove infected lower leaves, improve airflow, avoid overhead watering, and apply a recommended copper or mancozeb fungicide if severe.",
        "hi": "संक्रमित निचली पत्तियों को हटा दें, हवा का प्रवाह रखें, ऊपर से सिंचाई से बचें और ज़रूरत पड़ने पर अनुशंसित फफूंदनाशी का उपयोग करें।",
        "bn": "আক্রান্ত নিচের পাতা ছেঁটে ফেলুন, বায়ু চলাচল বাড়ান, ওপর থেকে জল দেওয়া এড়িয়ে চলুন এবং প্রয়োজনে অনুমোদিত ছত্রাকনাশক ব্যবহার করুন।",
    },
    "late_blight": {
        "en": "Isolate and destroy severely infected plants immediately, stop overhead irrigation, and consult local agronomy guidance for late-blight fungicides.",
        "hi": "अधिक संक्रमित पौधों को तुरंत अलग कर नष्ट करें, ऊपर से सिंचाई रोकें और लेट ब्लाइट के लिए कृषि विशेषज्ञ से सलाह लें।",
        "bn": "অতিরিক্ত আক্রান্ত গাছ দ্রুত আলাদা করে নষ্ট করুন, ওপর থেকে সেচ বন্ধ করুন এবং লেট ব্লাইটের জন্য কৃষি বিশেষজ্ঞের পরামর্শ নিন।",
    },
    "healthy": {
        "en": "No blight symptoms detected. Maintain balanced fertilization, consistent soil moisture, and routine scouting.",
        "hi": "ब्लाइट के लक्षण नहीं मिले। संतुलित खाद, उचित नमी और नियमित निगरानी जारी रखें।",
        "bn": "ব্লাইটের কোনো লক্ষণ পাওয়া যায়নি। সুষম সার, সঠিক আর্দ্রতা এবং নিয়মিত পর্যবেক্ষণ বজায় রাখুন।",
    },
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_remedy_bundle(label: str):
    key = normalize_label_key(label)
    if key in REMEDIES:
        return REMEDIES[key]
    if "early" in key:
        return REMEDIES["early_blight"]
    if "late" in key:
        return REMEDIES["late_blight"]
    if "healthy" in key:
        return REMEDIES["healthy"]
    return None


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                filename TEXT NOT NULL,
                image_hash TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL
            )
            """
        )
        conn.commit()


def log_prediction(filename: str, image_hash: str, label: str, confidence: float):
    timestamp = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions (timestamp, filename, image_hash, label, confidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, filename, image_hash, label, confidence),
        )
        conn.commit()


def fetch_history(limit: int = 25):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, filename, label, confidence
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return rows


@st.cache_resource
def load_model_and_classes():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
        classes = checkpoint.get("classes")
    else:
        state_dict = checkpoint
        classes = None

    if not classes and CLASSES_PATH.exists():
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            classes = json.load(f)

    if not classes:
        raise ValueError("Class labels not found in checkpoint or classes.json.")

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(classes))
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model, classes


def main():
    st.set_page_config(page_title="Potato Leaf Disease Classifier", layout="wide")
    st.title("Potato Leaf Disease Classifier")

    init_db()

    lang = st.sidebar.selectbox(
        "Remedy Language",
        options=[("English", "en"), ("Hindi", "hi"), ("Bengali", "bn")],
        format_func=lambda item: item[0],
    )[1]

    try:
        model, classes = load_model_and_classes()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

    uploaded_file = st.file_uploader("Upload a potato leaf image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        image_hash = hashlib.sha256(raw_bytes).hexdigest()

        try:
            image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        except Exception:
            st.error("Could not read this image. Please upload a valid JPG or PNG.")
            image = None

    if uploaded_file is not None and image is not None:
        input_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probs = torch.softmax(model(input_tensor), dim=1)[0]
            conf, idx = torch.max(probs, dim=0)

        label = classes[idx.item()]
        confidence = float(conf.item()) * 100.0
        display_label = re.sub(r"_+", " ", label).strip().title()

        if st.session_state.get("last_logged_hash") != image_hash:
            log_prediction(uploaded_file.name, image_hash, label, confidence)
            st.session_state["last_logged_hash"] = image_hash

        col1, col2 = st.columns([1, 1.2])
        with col1:
            st.image(image, caption=uploaded_file.name, width="stretch")
        with col2:
            st.subheader(f"Prediction: {display_label}")
            st.metric("Confidence", f"{confidence:.2f}%")

            unsure = confidence < LOW_CONFIDENCE
            severity = "Uncertain" if unsure else SEVERITY.get(normalize_label_key(label), "Unknown")
            remedy_bundle = get_remedy_bundle(label)
            if unsure:
                st.caption("Tentative advice only. Confirm the diagnosis before treating.")
            if unsure:
                st.warning("Low confidence. Upload a clearer, closer photo of a single potato leaf.")
                st.write("Top predictions:")
                top_probs, top_ids = torch.topk(probs, k=min(3, len(classes)))
                for p, i in zip(top_probs.tolist(), top_ids.tolist()):
                    st.write(f"- {normalize_label_key(classes[i]).replace('_', ' ').title()}: {p:.1%}")
            else:
                st.write(f"Severity: {severity}")
            if remedy_bundle:
                st.info(remedy_bundle.get(lang, remedy_bundle["en"]))

            report_text = (
                f"File: {uploaded_file.name}\n"
                f"Prediction: {display_label} ({label})\n"
                f"Confidence: {confidence:.2f}%\n"
                f"Severity: {severity}\n"
                f"Remedy: {(remedy_bundle or {}).get(lang, 'N/A')}\n"
            )
            st.download_button(
                "Download Report (.txt)",
                data=report_text,
                file_name=f"{Path(uploaded_file.name).stem}_report.txt",
                mime="text/plain",
            )

    st.divider()
    st.subheader("Recent Predictions")
    history_rows = fetch_history()
    if history_rows:
        st.dataframe(
            [
                {
                    "Timestamp": ts,
                    "File": fname,
                    "Prediction": re.sub(r"_+", " ", lbl).strip().title(),
                    "Confidence (%)": round(conf, 2),
                }
                for ts, fname, lbl, conf in history_rows
            ],
            width="stretch",
        )
    else:
        st.caption("No predictions logged yet.")


if __name__ == "__main__":
    main()