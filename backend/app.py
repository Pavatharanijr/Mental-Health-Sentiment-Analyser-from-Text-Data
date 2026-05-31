"""
MindSense — app.py
Flask REST API server for mental health sentiment analysis.
Exposes 5 endpoints under /api/.
"""

import os
import re
import json
import sqlite3
import joblib
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'sentiment_model.joblib')
META_PATH  = os.path.join(BASE_DIR, '..', 'models', 'metadata.json')
DB_PATH    = os.path.join(BASE_DIR, '..', 'data', 'analyses.db')

# ---------------------------------------------------------------------------
# Load ML model
# ---------------------------------------------------------------------------
model        = None
model_loaded = False
model_meta   = {}

try:
    model        = joblib.load(MODEL_PATH)
    model_loaded = True
    print("✓ ML model loaded successfully")
except Exception as e:
    print(f"⚠ Model not found — run train_model.py first. ({e})")

try:
    with open(META_PATH) as f:
        model_meta = json.load(f)
except Exception:
    model_meta = {}

# VADER
vader = SentimentIntensityAnalyzer()

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
def get_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            text           TEXT    NOT NULL,
            ml_label       TEXT,
            vader_compound REAL,
            confidence     REAL,
            risk_level     TEXT,
            timestamp      TEXT,
            word_count     INTEGER
        )
    """)
    conn.commit()
    conn.close()


def store_analysis(text, ml_label, vader_compound, confidence, risk_level, word_count):
    conn = get_db()
    conn.execute(
        """INSERT INTO analyses
           (text, ml_label, vader_compound, confidence, risk_level, timestamp, word_count)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (text, ml_label, vader_compound, confidence, risk_level,
         datetime.now().isoformat(), word_count)
    )
    conn.commit()
    conn.close()


init_db()

# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------------------------------
# Crisis keywords
# ---------------------------------------------------------------------------
CRISIS_KEYWORDS = [
    'suicide', 'kill myself', 'end my life', 'want to die',
    'self harm', 'self-harm', 'overdose', 'no reason to live',
    'jump off', 'hang myself', 'not worth living', 'better off dead',
    'hurt myself', 'goodbye forever', 'give up on life',
    'end it all', 'take my life', 'don\'t want to live',
    'do not want to live', 'thinking about dying'
]


def get_crisis_keywords(text: str) -> list:
    text_lower = text.lower()
    return [kw for kw in CRISIS_KEYWORDS if kw in text_lower]


# ---------------------------------------------------------------------------
# Risk level
# ---------------------------------------------------------------------------
def get_risk_level(ml_label: str, vader_compound: float, confidence: float) -> str:
    if ml_label == 'crisis':
        return 'critical'
    if ml_label == 'negative' and vader_compound < -0.5:
        return 'high'
    if ml_label == 'negative':
        return 'moderate'
    if ml_label == 'neutral':
        return 'low'
    return 'minimal'   # positive


# ---------------------------------------------------------------------------
# Emotion profile
# ---------------------------------------------------------------------------
JOY_WORDS     = ['happy', 'joy', 'grateful', 'wonderful', 'smile', 'laugh',
                  'excited', 'hopeful', 'love', 'cheerful', 'delight', 'bliss',
                  'content', 'pleased', 'glad', 'elated', 'optimistic', 'proud']
SADNESS_WORDS = ['sad', 'cry', 'hopeless', 'empty', 'grief', 'despair',
                  'miserable', 'depressed', 'lonely', 'heartbroken', 'sorrow',
                  'tears', 'worthless', 'lost', 'broken', 'numb', 'hollow']
FEAR_WORDS    = ['scared', 'terrified', 'panic', 'anxiety', 'dread', 'afraid',
                  'nervous', 'worried', 'phobia', 'terror', 'horror', 'uneasy',
                  'apprehensive', 'paranoid', 'overwhelmed', 'stress']
ANGER_WORDS   = ['angry', 'hate', 'rage', 'irritated', 'frustrated', 'furious',
                  'annoyed', 'bitter', 'resentful', 'hostile', 'mad', 'outraged',
                  'disgusted', 'enraged', 'livid']


def keyword_score(text: str, word_list: list) -> float:
    words = text.lower().split()
    hits  = sum(1 for w in words if w in word_list)
    return min(hits / max(len(words), 1) * 3, 1.0)


def get_emotion_profile(text: str, vader_scores: dict) -> dict:
    joy     = keyword_score(text, JOY_WORDS)
    sadness = keyword_score(text, SADNESS_WORDS)
    fear    = keyword_score(text, FEAR_WORDS)
    anger   = keyword_score(text, ANGER_WORDS)

    # Blend keyword frequency with VADER
    joy_blend     = (joy * 0.5) + (vader_scores['pos'] * 0.5)
    neg_blend_raw = (sadness * 0.4 + fear * 0.3 + anger * 0.3) * 0.5 \
                    + (vader_scores['neg'] * 0.5)

    sadness_final = neg_blend_raw * (sadness / max(sadness + fear + anger, 0.001))
    fear_final    = neg_blend_raw * (fear    / max(sadness + fear + anger, 0.001))
    anger_final   = neg_blend_raw * (anger   / max(sadness + fear + anger, 0.001))

    if sadness + fear + anger == 0:
        sadness_final = fear_final = anger_final = 0.0

    neutral_score = vader_scores['neu']

    total = joy_blend + sadness_final + fear_final + anger_final + neutral_score
    if total == 0:
        total = 1

    return {
        "joy":     round(joy_blend     / total * 100, 1),
        "sadness": round(sadness_final / total * 100, 1),
        "fear":    round(fear_final    / total * 100, 1),
        "anger":   round(anger_final   / total * 100, 1),
        "neutral": round(neutral_score / total * 100, 1),
    }


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------
SUGGESTIONS = {
    ("positive", "minimal"): [
        "Keep up the great work on your mental wellness journey!",
        "Write down what's working well to reinforce positive habits.",
        "Consider sharing your coping strategies with others.",
        "Maintain your exercise and self-care routines.",
        "Set a new small goal to keep growing."
    ],
    ("neutral", "low"): [
        "Continue with your current wellness routine — consistency matters.",
        "Try adding one new positive activity to your week.",
        "Check in with a trusted friend or family member.",
        "Practice mindfulness for a few minutes each day.",
        "Celebrate small wins and progress."
    ],
    ("negative", "moderate"): [
        "Consider reaching out to a mental health professional.",
        "Try a grounding exercise: name 5 things you can see right now.",
        "Be gentle with yourself — difficult feelings are temporary.",
        "Reach out to someone you trust and share how you feel.",
        "Take a short walk or engage in light physical activity."
    ],
    ("negative", "high"): [
        "Please consider contacting a mental health helpline today.",
        "Reach out to a trusted person in your life right now.",
        "Try a breathing exercise: inhale 4 counts, hold 4, exhale 6.",
        "Remove yourself from any unsafe environment if possible.",
        "Remember: this feeling is temporary and help is available."
    ],
    ("crisis", "critical"): [
        "Please contact a crisis helpline immediately — you are not alone.",
        "Reach out to someone you trust right now.",
        "Go to your nearest emergency room if you are in immediate danger.",
        "Remove access to any means of self-harm if it is safe to do so.",
        "You matter and your life has value — please seek help now."
    ],
}


def get_suggestions(ml_label: str, risk_level: str) -> list:
    key = (ml_label, risk_level)
    if key in SUGGESTIONS:
        return SUGGESTIONS[key]
    # Fallback
    return [
        "Take care of yourself today.",
        "Reach out to someone you trust.",
        "Consider speaking with a mental health professional.",
        "Practice self-compassion.",
        "Remember that help is always available."
    ]


# ---------------------------------------------------------------------------
# Crisis resources (India)
# ---------------------------------------------------------------------------
CRISIS_RESOURCES = [
    {"name": "iCall",                "number": "9152987821",    "hours": "Mon–Sat, 8am–10pm"},
    {"name": "VANDREVALA Foundation","number": "1860-2662-345", "hours": "24/7"},
    {"name": "Emergency Services",   "number": "112",           "hours": "24/7"},
]


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.route('/api/health', methods=['GET'])
def health():
    conn  = get_db()
    count = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    conn.close()
    return jsonify({
        "status":         "ok",
        "model_loaded":   model_loaded,
        "total_analyses": count,
        "model_accuracy": model_meta.get("accuracy", None)
    })


@app.route('/api/analyse', methods=['POST'])
def analyse():
    data = request.get_json(silent=True)

    # Validation
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400

    text = data['text'].strip()

    if len(text) < 3:
        return jsonify({"error": "Text too short"}), 400
    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 chars)"}), 400

    word_count = len(text.split())

    # ML Prediction
    if model_loaded:
        cleaned    = clean_text(text)
        probs_arr  = model.predict_proba([cleaned])[0]
        classes    = model.classes_
        probs_dict = {c: round(float(p) * 100, 1) for c, p in zip(classes, probs_arr)}
        ml_label   = classes[probs_arr.argmax()]
        confidence = round(float(probs_arr.max()) * 100, 1)
    else:
        # Default equal probabilities when model not loaded
        probs_dict = {"positive": 25.0, "neutral": 25.0, "negative": 25.0, "crisis": 25.0}
        ml_label   = "neutral"
        confidence = 25.0

    # VADER
    vader_raw    = vader.polarity_scores(text)
    vader_scores = {
        "compound": round(vader_raw['compound'], 4),
        "positive": round(vader_raw['pos'] * 100, 1),
        "negative": round(vader_raw['neg'] * 100, 1),
        "neutral":  round(vader_raw['neu'] * 100, 1),
    }

    # Risk + crisis keyword check
    risk_level      = get_risk_level(ml_label, vader_raw['compound'], confidence)
    crisis_keywords = get_crisis_keywords(text)

    # Override if crisis keywords detected
    if crisis_keywords and ml_label != 'crisis':
        ml_label   = 'crisis'
        risk_level = 'critical'

    # Emotion profile
    emotions = get_emotion_profile(text, vader_raw)

    # Suggestions
    suggestions = get_suggestions(ml_label, risk_level)

    # Crisis resources (only for high/critical)
    resources = CRISIS_RESOURCES if risk_level in ('high', 'critical') else []

    # Persist
    store_analysis(text, ml_label, vader_raw['compound'],
                   confidence / 100, risk_level, word_count)

    return jsonify({
        "ml_label":        ml_label,
        "confidence":      confidence,
        "probabilities":   probs_dict,
        "vader":           vader_scores,
        "emotions":        emotions,
        "risk_level":      risk_level,
        "crisis_keywords": crisis_keywords,
        "suggestions":     suggestions,
        "crisis_resources": resources,
        "word_count":      word_count,
        "timestamp":       datetime.now().isoformat()
    })


@app.route('/api/history', methods=['GET'])
def history():
    limit = request.args.get('limit', 20, type=int)
    limit = max(1, min(limit, 200))

    conn = get_db()
    rows = conn.execute(
        """SELECT id, text, ml_label, vader_compound, confidence,
                  risk_level, timestamp, word_count
           FROM analyses
           ORDER BY id DESC
           LIMIT ?""",
        (limit,)
    ).fetchall()
    conn.close()

    return jsonify({
        "history": [dict(r) for r in rows],
        "count":   len(rows)
    })


@app.route('/api/stats', methods=['GET'])
def stats():
    conn = get_db()

    # Label counts
    label_rows = conn.execute(
        "SELECT ml_label, COUNT(*) as count FROM analyses GROUP BY ml_label"
    ).fetchall()
    label_counts = {r['ml_label']: r['count'] for r in label_rows}

    # Risk distribution
    risk_rows = conn.execute(
        "SELECT risk_level, COUNT(*) as count FROM analyses GROUP BY risk_level"
    ).fetchall()
    risk_dist = {r['risk_level']: r['count'] for r in risk_rows}

    # Averages
    avg_row = conn.execute(
        "SELECT AVG(confidence) as avg_conf, AVG(vader_compound) as avg_vader FROM analyses"
    ).fetchone()

    # 7-day trend
    trend_rows = conn.execute(
        """SELECT DATE(timestamp) as date, COUNT(*) as count, ml_label
           FROM analyses
           WHERE timestamp >= datetime('now', '-7 days')
           GROUP BY DATE(timestamp), ml_label
           ORDER BY DATE(timestamp)"""
    ).fetchall()

    total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
    conn.close()

    return jsonify({
        "total_analyses":   total,
        "label_counts":     label_counts,
        "risk_distribution": risk_dist,
        "avg_confidence":   round(avg_row['avg_conf'] * 100, 1) if avg_row['avg_conf'] else 0,
        "avg_vader_compound": round(avg_row['avg_vader'], 4) if avg_row['avg_vader'] else 0,
        "seven_day_trend":  [dict(r) for r in trend_rows],
        "model_meta":       model_meta
    })


@app.route('/api/clear', methods=['DELETE'])
def clear():
    conn = get_db()
    conn.execute("DELETE FROM analyses")
    conn.commit()
    conn.close()
    return jsonify({"message": "All analyses cleared successfully"})


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 50)
    print("  MindSense API Server")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
