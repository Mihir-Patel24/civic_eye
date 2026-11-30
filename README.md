# Civic Eye — Voice-First Civic Grievance & Resolution Platform

> **Built for Scaler Whisper AI Hackathon ("India Runs on Voice")**

**Civic Eye** is an AI-powered civic issue reporting, verification, and municipal tracking platform. Citizens can report urban issues (potholes, garbage dumps, broken streetlights, waterlogging, encroachments) by simply **speaking in Indian languages**, uploading photos, or pinning locations—while AI classifies, verifies, drafts formal complaints, and routes them to authorities.

---

## Key Features

- **Multilingual Voice-First Reporting (Whisper AI):**
  - Live browser audio capture (`MediaRecorder`) and audio file upload processed via **OpenAI Whisper (`whisper-1`)** / Groq Whisper (`whisper-large-v3-turbo`) with automatic language detection (`en-IN`, `hi-IN`, `mr-IN`, `gu-IN`, `ta-IN`, `te-IN`).
  - `SpeechAnalyzer` extracts issue category, landmark/location, urgency level, and keywords directly from transcribed speech.
- **Computer Vision Issue Detection (YOLOv8):**
  - Custom trained YOLO model (`best.pt`) detects `pothole`, `garbage`, `streetlight`, `waterlogging`, and `encroachment` from uploaded photos and renders annotated bounding-box previews.
  - Automatic EXIF GPS extraction from photos.
- **Multi-Layer Fake & Duplicate Detection:**
  - **AI-Generated Image Detection:** Inspects EXIF metadata, camera tags, filenames, and dimensions.
  - **Geospatial & Text Deduplication:** Haversine proximity check (100m radius), TF-IDF cosine similarity, and temporal burst detection.
- **Automated Formal Complaint Drafting:**
  - Generates official municipal complaint letters via Groq LLM (`ComplaintWriter`) with structured template fallbacks in English and Hindi.
- **Gamification & Anti-Abuse System:**
  - Rewards genuine resolved reports (`+10` points), penalizes fake reports (`-5` points), enforces pending limits, temporary blocks (`-20`), and permanent bans (`-40`), with citizen levels, badges, and a public leaderboard.
- **Interactive Map, Tracking & Admin Dashboard:**
  - Live Leaflet.js map view, 8-character complaint ID tracking, authority/admin review dashboard, and a hybrid FAQ + OpenAI chatbot.

---

## Tech Stack

- **Backend:** Python 3.11+, Flask, Flask-CORS, Flask-JWT-Extended
- **Database:** MongoDB (PyMongo)
- **Voice & NLP:** OpenAI Whisper (`whisper-1`), SpeechRecognition, HuggingFace Transformers (`facebook/bart-large-mnli`), Groq API
- **Computer Vision:** Ultralytics YOLOv8 (`best.pt`), Pillow, scikit-learn (TF-IDF)
- **Frontend:** Jinja2 HTML templates, CSS, Vanilla JS, Leaflet.js

---

## Quick Setup

### Option 1: One-Command Docker Setup (No API Keys Required)
```bash
git clone https://github.com/Mihir-Patel24/civic_eye.git
cd civic_eye
docker compose up --build
```
Then open `http://localhost:5000` in your browser.  
*(Includes a local MongoDB 7 container and runs out-of-the-box without any `.env` or API keys. Optional `OPENAI_API_KEY` / `GROQ_API_KEY` can be passed via environment variables if desired.)*

### Option 2: Local Python Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Mihir-Patel24/civic_eye.git
   cd civic_eye
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables (`.env`)**
   See `.env.example` for optional keys.

4. **Run the application**
   ```bash
   python main.py
   ```
   Open `http://localhost:5000` in your browser.

---

## Team — Segmentation Fault

- **Tanmay Nikhare**
- **Pratik Nikam**
- **Mihir Patel**
- **Paresh Morankar**
