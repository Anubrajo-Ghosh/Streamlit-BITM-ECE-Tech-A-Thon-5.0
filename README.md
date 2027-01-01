# 🌱 AI Crop Health & Disease Diagnostic Portal

An AI-powered web app that lets a farmer upload a photo of a leaf and instantly get a disease diagnosis, a confidence score, and a remedy tip — in English, Hindi or Bengali.

Built for **BITM ECE Tech-A-Thon 5.0** — Agro-Tech Problem Statement 1: *Crop Disease Detection Web App for Farmers*.

**Live demo:** https://agroscan-bitm-ece-tech-a-thon-5.streamlit.app

## Problem

Farmers often notice a diseased leaf too late, after the infection has already spread. Expert/vet access is sparse in rural areas, and without a clear diagnosis, wrong remedies waste money and time.

## Solution

Upload a leaf photo → a fine-tuned MobileNetV2 model classifies the disease → the app shows the top prediction and a severity badge with a remedy tip (or, if unsure, a warning and the top 3 classes) in the farmer's chosen language. Every check is logged so past results can be revisited.

## Features

- 📸 Simple browser-based image upload
- 🧠 Disease classification via a fine-tuned MobileNetV2 (transfer learning)
- 🔢 Top-3 predictions with confidence scores when the model is unsure
- ⚠️ Low-confidence warning to prompt a clearer photo
- 🩺 Severity tagging (Healthy / Moderate / Critical)
- 🌐 Multilingual remedy tips (English, Hindi & Bengali)
- 📋 Persistent upload history (SQLite — survives app restarts)
- 📄 Downloadable diagnostic report (.txt) per prediction

## Tech Stack

| Layer | Tech |
|---|---|
| Model | PyTorch, torchvision — MobileNetV2 (transfer learning) |
| Training | `ImageFolder` dataset pipeline, stratified 70/15/15 split, Adam optimizer, CrossEntropyLoss |
| Frontend / App | Streamlit |
| Storage | SQLite (prediction history) |

## Project Structure

```
.
├── app.py                    # Streamlit web app
├── train.py                  # Model training script
├── potato_model.pth          # Trained model weights
├── classes.json              # Class labels
├── requirements.txt          # Python dependencies
└── README.md
```

## Setup & Run

1. Clone the repo and move into it:
   ```bash
   git clone https://github.com/Anubrajo-Ghosh/Streamlit-BITM-ECE-Tech-A-Thon-5.0
   cd Streamlit-BITM-ECE-Tech-A-Thon-5.0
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

4. Make sure `potato_model.pth` is in the project root (train your own with `train.py`, or use the one included).

5. Run the app:
   ```bash
   streamlit run app.py
   ```

6. Open the local URL Streamlit prints (usually `http://localhost:8501`).

A `history.db` SQLite file is created automatically on first run to store your upload history.

## Training Your Own Model

**Dataset:** [PlantVillage Potato Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/aarishasifkhan/plantvillage-potato-disease-dataset)

`train.py` expects a dataset folder structured for `torchvision.datasets.ImageFolder` (one subfolder per class, e.g. `dataset/Potato___Early_blight/`, `dataset/Potato___Late_blight/`, `dataset/Potato___healthy/`). Update `DATA_DIR` in `train.py` to point to your dataset, then run:

```bash
python train.py
```

This fine-tunes MobileNetV2's classifier head and saves the result as `potato_model.pth`.

The included `potato_model.pth` was trained with an earlier 80/20 split. The current script uses a stratified 70/15/15 split.

## Limitations

- Only potato leaves are supported. Other images can still get a confident (wrong) diagnosis.
- The 70% low-confidence cutoff has not been tuned on field photos.
- Accuracy on real field photos has not been established.

## Future Scope

- Add a "not a potato leaf" class
- Expand beyond potato to 3–5+ crop classes using the full PlantVillage dataset
- On-device / offline inference for low-connectivity villages
- SMS-based remedy delivery for farmers without smartphones
- Farmer login with per-user history

## Team

**Team Binary Biologists**

- Anubrajo Ghosh
- Prabrisha Basu

2nd Year B.Sc. (Honours) Microbiology<br>
Postgraduate and Research Department of Microbiology<br>
St. Xavier's College (Autonomous), Kolkata

Built for BITM ECE Tech-A-Thon 5.0 — Agro-Tech Problem Statement 1.
