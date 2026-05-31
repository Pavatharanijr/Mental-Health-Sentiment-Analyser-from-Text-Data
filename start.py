"""
MindSense — start.py
Single-command launcher:
  1. Trains the model (only if not already trained)
  2. Starts Flask API on port 5000 (background thread)
  3. Starts frontend HTTP server on port 8080 (background thread)
  4. Opens browser automatically
"""

import subprocess
import sys
import os
import time
import webbrowser
import threading

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'models', 'sentiment_model.joblib')
BACKEND_DIR  = os.path.join(BASE_DIR, 'backend')
FRONTEND_DIR = os.path.join(BASE_DIR, 'frontend')

PYTHON = sys.executable

def banner(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")

# ── Step 1: Train model if not present ───────────────────────
if os.path.exists(MODEL_PATH):
    print("\n  ✓ Model already trained — skipping training")
else:
    banner("Step 1/3 — Training ML model (first time only ~5 sec)")
    subprocess.check_call([PYTHON, 'train_model.py'], cwd=BACKEND_DIR)
    print("  ✓ Model trained and saved")

# ── Step 2: Start Flask API in background ────────────────────
banner("Step 2/3 — Starting Flask API  →  http://localhost:5000")
flask_proc = subprocess.Popen(
    [PYTHON, 'app.py'],
    cwd=BACKEND_DIR
)
time.sleep(2)
print("  ✓ Flask API running")

# ── Step 3: Start frontend server in background ──────────────
banner("Step 3/3 — Starting Frontend   →  http://localhost:8080")
frontend_proc = subprocess.Popen(
    [PYTHON, '-m', 'http.server', '8080'],
    cwd=FRONTEND_DIR
)
time.sleep(1)
print("  ✓ Frontend server running")

# ── Open browser ──────────────────────────────────────────────
webbrowser.open('http://localhost:8080')

print("\n" + "="*55)
print("  ✅  MindSense is live!")
print("      Browser  →  http://localhost:8080")
print("      API      →  http://localhost:5000")
print("\n  Press Ctrl+C to stop.")
print("="*55 + "\n")

try:
    flask_proc.wait()
except KeyboardInterrupt:
    print("\n  Shutting down...")
    flask_proc.terminate()
    frontend_proc.terminate()
    print("  ✓ Stopped. Goodbye!")
