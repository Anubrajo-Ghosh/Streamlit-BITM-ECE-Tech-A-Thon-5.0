# 🌱 AI Crop Health & Disease Diagnostic Portal

An AI-powered web app that lets a farmer upload a photo of a leaf and instantly get a disease diagnosis, a confidence score, and a remedy tip — in English or Hindi.

Built for **BITM ECE Tech-A-Thon** — Agro-Tech Problem Statement 1: *Crop Disease Detection Web App for Farmers*.

## Problem

Farmers often notice a diseased leaf too late, after the infection has already spread. Expert/vet access is sparse in rural areas, and without a clear diagnosis, wrong remedies waste money and time.

## Solution

Upload a leaf photo → a fine-tuned MobileNetV2 model classifies the disease → the app shows the top prediction (plus top-3 if the model is unsure), a severity badge, and a remedy tip in the farmer's chosen language. Every check is logged so past results can be revisited.

## Features

- 📸 Simple browser-based image upload — no installation needed
- 🧠 Disease classification via a fine-tuned MobileNetV2 (transfer learning)
- 🔢 Top-3 predictions with confidence scores when the model is unsure
- ⚠️ Low-confidence warning to prompt a clearer photo
- 🩺 Severity tagging (Healthy / Moderate / Critical)
- 🌐 Multilingual remedy tips (English & Hindi)
- 📋 Persistent upload history (SQLite — survives app restarts)
- 📄 Downloadable diagnostic report (.txt) per prediction

## Tech Stack

| Layer | Tech |
|---|---|
| Model | PyTorch, torchvision — MobileNetV2 (transfer learning) |
| Training | `ImageFolder` dataset pipeline, 80/20 split, Adam optimizer, CrossEntropyLoss |
| Frontend / App | Streamlit |
| Storage | SQLite (prediction history) |

## Project Structure

```
.
├── app.py                    # Streamlit web app
├── train.py                  # Model training script
├── crop_disease_model.pth    # Trained model weights
├── requirements.txt          # Python dependencies
└── README.md
```

## Setup & Run

1. Clone the repo and move into it:
   ```bash
   git clone <Streamlit-BITM-ECE-Tech-A-Thon-5.0>
   cd <repo-folder>
   ```

2. (Recommended) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Make sure `crop_disease_model.pth` is in the project root (train your own with `train.py`, or use the one included).

5. Run the app:
   ```bash
   streamlit run app.py
   ```

6. Open the local URL Streamlit prints (usually `http://localhost:8501`).

A `history.db` SQLite file is created automatically on first run to store your upload history.

## Training Your Own Model

`train.py` expects a dataset folder structured for `torchvision.datasets.ImageFolder` (one subfolder per class, e.g. `dataset/Potato_Early_Blight/`, `dataset/Potato_Late_Blight/`, `dataset/Potato_Healthy/`). Update `DATA_DIR` in `train.py` to point to your dataset, then run:

```bash
python train.py
```

This fine-tunes MobileNetV2's classifier head and saves the result as `crop_disease_model.pth`.

## Future Scope

- Expand beyond potato to 3–5+ crop classes using the full PlantVillage dataset
- On-device / offline inference for low-connectivity villages
- SMS-based remedy delivery for farmers without smartphones
- Farmer login with per-user history

## **Team**

**Team Binary Biologists**

- Anubrajo Ghosh
- Prabrisha Basu

2nd Year B.Sc. (Honours) Microbiology

Postgraduate and Research Department of Microbiology

St. Xavier's College (Autonomous), Kolkata

Built for BITM ECE Tech-A-Thon — Agro-Tech Problem Statement 1.
