# 🧠 MindSense — Mental Health Sentiment Analyser

A fully local, offline-first machine learning application for analysing mental health sentiment from text data. No paid API keys, no internet required after setup.

---

## 📁 Project Structure

```
Sentiment Analyser/
├── backend/
│   ├── app.py              ← Flask REST API server
│   └── train_model.py      ← ML model training script
├── frontend/
│   └── index.html          ← Web UI (Vanilla JS)
├── models/                 ← Auto-created on first run
│   ├── sentiment_model.joblib
│   └── metadata.json
├── data/                   ← Auto-created on first run
│   └── analyses.db         ← SQLite database
├── requirements.txt
├── start.py                ← One-command startup
└── README.md
```

---

## 🚀 Getting Started

### Option 1 — One Command (Recommended)

```bash
py start.py
```

This will automatically train the model (first time only), start the Flask API, launch the frontend server, and open your browser.

---

### Option 2 — Manual Steps

```bash
# 1. Install dependencies
py -m pip install -r requirements.txt

# 2. Train the model (only once)
cd backend
py train_model.py

# 3. Start backend (new terminal)
py app.py

# 4. Serve frontend (new terminal)
cd ../frontend
py -m http.server 8080
```

Then open `http://localhost:8080` in your browser.

---

## 🤖 Machine Learning Pipeline

| Component        | Details                                  |
|------------------|------------------------------------------|
| Vectoriser       | TF-IDF (unigrams + bigrams, 5000 feats)  |
| Classifier       | Logistic Regression (lbfgs solver)       |
| Sentiment Engine | VADER (rule-based, lexicon)              |
| Database         | SQLite (local, no setup needed)          |
| Labels           | positive / neutral / negative / crisis   |
| Training Data    | 195 labelled mental health sentences     |

### How it works

1. **Text Preprocessing** — lowercase, remove URLs, strip punctuation
2. **TF-IDF Vectorisation** — converts text to numerical features
3. **ML Classification** — predicts one of 4 sentiment labels
4. **VADER Analysis** — provides compound score + pos/neg/neu breakdown
5. **Emotion Profiling** — detects joy, sadness, fear, anger, neutral
6. **Risk Assessment** — determines risk level (minimal → critical)
7. **Crisis Detection** — keyword-based override for immediate safety flags
8. **Storage** — saves results to local SQLite DB

---

## 🌐 API Endpoints

Base URL: `http://localhost:5000/api`

| Method | Endpoint    | Description                      |
|--------|-------------|----------------------------------|
| GET    | `/health`   | Server status and model info     |
| POST   | `/analyse`  | Analyse text sentiment           |
| GET    | `/history`  | Get past analyses (default: 20)  |
| GET    | `/stats`    | Aggregate statistics             |
| DELETE | `/clear`    | Clear all history                |

### POST /api/analyse

**Request:**
```json
{ "text": "I feel hopeful about my recovery today." }
```

**Response:**
```json
{
  "ml_label": "positive",
  "confidence": 87.3,
  "probabilities": { "positive": 87.3, "neutral": 6.1, "negative": 5.2, "crisis": 1.4 },
  "vader": { "compound": 0.5719, "positive": 47.0, "negative": 0.0, "neutral": 53.0 },
  "emotions": { "joy": 42.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "neutral": 53.0 },
  "risk_level": "minimal",
  "crisis_keywords": [],
  "suggestions": ["Keep up the great work on your mental wellness journey!"],
  "crisis_resources": [],
  "word_count": 8,
  "timestamp": "2025-01-01T12:00:00"
}
```

---

## 🏥 Crisis Resources (India)

| Helpline              | Number           | Hours             |
|-----------------------|------------------|-------------------|
| iCall                 | 9152987821       | Mon–Sat 8am–10pm  |
| VANDREVALA Foundation | 1860-2662-345    | 24/7              |
| Emergency Services    | 112              | 24/7              |

> Crisis resources are automatically included in the API response when risk level is **high** or **critical**.

---

## ⚠️ Disclaimer

This tool is for **educational and informational purposes only**. It is NOT a clinical diagnostic tool and should NOT replace professional mental health care. If you or someone you know is in crisis, please contact a qualified mental health professional or call emergency services immediately.

---

## 🛡️ Privacy

- All data is stored **locally** on your machine
- No external API calls (no internet needed after setup)
- No user tracking or analytics
- Database can be cleared anytime via the UI or `DELETE /api/clear`
