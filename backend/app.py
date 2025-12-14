# backend/app.py - COMPLETE FIXED VERSION
"""
Flask backend with:
- Smart date detection ("today", "tomorrow", etc.)
- Task completion that hides completed tasks
- RL agent training on completion
"""
import os
import json
import re
from pathlib import Path
from datetime import datetime, timedelta

from flask import Flask, request, jsonify, send_from_directory, make_response
from flask_cors import CORS

import joblib
import torch
import numpy as np

# Auth libraries
import bcrypt
import jwt

# -------------------------
# Config
# -------------------------
BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

VECT_PATH = "tfidf_vectorizer.joblib"
SCALER_PATH = "scaler.joblib"
LABEL_PATH = "label_encoder.joblib"
MODEL_CHECKPOINT_PATH = "classifier_checkpoint.pth"

# JWT config
JWT_SECRET = os.getenv("JWT_SECRET", "your-secret-key-change-in-production")
JWT_ALG = "HS256"
JWT_EXP_MINUTES = int(os.getenv("JWT_EXP_MINUTES", 60 * 24 * 7))

# -------------------------
# Flask app with CORS
# -------------------------
app = Flask(__name__, static_folder=None)

CORS(app, 
     resources={r"/*": {
         "origins": ["http://localhost:5001", "http://127.0.0.1:5001"],
         "supports_credentials": True
     }},
     supports_credentials=True,
     allow_headers=["Content-Type", "Authorization"],
     expose_headers=["Set-Cookie"],
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])

# Globals
VECT = None
SCALER = None
LABEL = None
MODEL = None

# In-memory storage
DEMO_USERS = {}
DEMO_TASKS = {}
TASK_ID_COUNTER = 1

# Smart reminder system
try:
    from smart_notification_system import SmartReminderScheduler
    reminder_scheduler = SmartReminderScheduler()
    reminder_scheduler.start_scheduler()
    app.logger.info("✅ Smart reminder scheduler started")
    REMINDERS_ENABLED = True
except Exception as e:
    app.logger.warning(f"⚠️ Smart reminders disabled: {e}")
    reminder_scheduler = None
    REMINDERS_ENABLED = False

def load_resources():
    """Load ML model and preprocessing resources"""
    global VECT, SCALER, LABEL, MODEL
    app.logger.info("Loading resources...")
    try:
        VECT = joblib.load(VECT_PATH) if Path(VECT_PATH).exists() else None
        SCALER = joblib.load(SCALER_PATH) if Path(SCALER_PATH).exists() else None
        LABEL = joblib.load(LABEL_PATH) if Path(LABEL_PATH).exists() else None

        if VECT and SCALER and LABEL:
            try:
                vocab_len = len(VECT.get_feature_names_out())
            except:
                vocab_len = len(VECT.vocabulary_) if hasattr(VECT, "vocabulary_") else 0
            num_len = len(getattr(SCALER, "mean_", [0,0]))
            input_dim = int(vocab_len + num_len)
            nclass = len(LABEL.classes_)
            
            class SimpleClassifier(torch.nn.Module):
                def __init__(self, input_dim, hidden=256, nclass=5):
                    super().__init__()
                    self.fc1 = torch.nn.Linear(input_dim, hidden)
                    self.fc2 = torch.nn.Linear(hidden, hidden//2)
                    self.fc3 = torch.nn.Linear(hidden//2, nclass)
                    self.dropout = torch.nn.Dropout(0.3)
                    self.relu = torch.nn.ReLU()
                
                def forward(self, x):
                    x = self.relu(self.fc1(x))
                    x = self.dropout(x)
                    x = self.relu(self.fc2(x))
                    x = self.dropout(x)
                    x = self.fc3(x)
                    return x
            
            MODEL = SimpleClassifier(input_dim=input_dim, hidden=256, nclass=nclass)
            
            if Path(MODEL_CHECKPOINT_PATH).exists():
                ck = torch.load(MODEL_CHECKPOINT_PATH, map_location="cpu")
                if isinstance(ck, dict) and "state_dict" in ck:
                    MODEL.load_state_dict(ck["state_dict"])
                else:
                    MODEL.load_state_dict(ck)
            MODEL.eval()
            app.logger.info("✓ Model loaded successfully")
        else:
            app.logger.warning("Model resources missing - prediction disabled")
    except Exception as e:
        app.logger.exception(f"Error loading resources: {e}")

load_resources()

# -------------------------
# Auth utilities
# -------------------------
def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def _check_password(password: str, pw_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), pw_hash.encode("utf-8"))
    except:
        return False

def _create_jwt(email: str, name: str = "") -> str:
    payload = {
        "sub": email,
        "name": name,
        "iat": datetime.utcnow(),
        "exp": datetime.utcnow() + timedelta(minutes=JWT_EXP_MINUTES)
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALG)
    return token if isinstance(token, str) else token.decode("utf-8")

def get_current_user(req):
    token = req.cookies.get("session")
    if not token:
        return None
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except:
        return None

# -------------------------
# Auth endpoints
# -------------------------
@app.route("/auth/signup", methods=["POST", "OPTIONS"])
def auth_signup():
    if request.method == "OPTIONS":
        return "", 204
    
    try:
        body = request.get_json() or {}
        email = (body.get("email") or "").strip().lower()
        password = body.get("password") or ""
        display_name = body.get("display_name", email.split("@")[0] if email else "")
        
        if not email or not password:
            return jsonify({"error": "email_and_password_required"}), 400
        if len(password) < 6:
            return jsonify({"error": "password_too_short"}), 400
        if email in DEMO_USERS:
            return jsonify({"error": "user_exists"}), 409
        
        DEMO_USERS[email] = {
            "email": email,
            "password_hash": _hash_password(password),
            "display_name": display_name,
            "created_at": datetime.utcnow().isoformat()
        }
        
        return jsonify({"status": "created", "email": email}), 201
    except Exception as e:
        return jsonify({"error": "signup_failed", "detail": str(e)}), 500

@app.route("/auth/login", methods=["POST", "OPTIONS"])
def auth_login():
    if request.method == "OPTIONS":
        return "", 204
    
    try:
        body = request.get_json() or {}
        email = (body.get("email") or "").strip().lower()
        password = body.get("password") or ""
        
        if not email or not password:
            return jsonify({"error": "email_and_password_required"}), 400

        user_data = DEMO_USERS.get(email)
        if not user_data:
            return jsonify({"error": "invalid_credentials"}), 401
        
        if not _check_password(password, user_data.get("password_hash", "")):
            return jsonify({"error": "invalid_credentials"}), 401

        token = _create_jwt(email, user_data.get("display_name", ""))
        resp = make_response(jsonify({
            "status": "ok",
            "email": email,
            "display_name": user_data.get("display_name", "")
        }))
        
        expires = datetime.utcnow() + timedelta(minutes=JWT_EXP_MINUTES)
        resp.set_cookie("session", token, httponly=True, secure=False, 
                       samesite="Lax", expires=expires)
        
        return resp, 200
    except Exception as e:
        return jsonify({"error": "login_failed", "detail": str(e)}), 500

@app.route("/auth/logout", methods=["POST", "OPTIONS"])
def auth_logout():
    if request.method == "OPTIONS":
        return "", 204
    resp = make_response(jsonify({"status": "logged_out"}))
    resp.set_cookie("session", "", expires=0)
    return resp

@app.route("/auth/me", methods=["GET"])
def auth_me():
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "not_authenticated"}), 401
    return jsonify({"email": user.get("sub"), "name": user.get("name", "")})

# -------------------------
# Static file serving
# -------------------------
@app.route("/", methods=["GET"])
def root():
    if FRONTEND_DIR.exists():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return send_from_directory(str(FRONTEND_DIR), "index.html")
    return jsonify({"app": "AI Study Planner", "status": "running"}), 200

@app.route("/<path:filename>", methods=["GET"])
def serve_static(filename):
    if FRONTEND_DIR.exists():
        file_path = FRONTEND_DIR / filename
        if file_path.exists():
            return send_from_directory(str(FRONTEND_DIR), filename)
    return jsonify({"error": "not_found"}), 404

# -------------------------
# API endpoints
# -------------------------
@app.route("/health", methods=["GET"])
def health():
    user = get_current_user(request)
    return jsonify({
        "status": "ok",
        "user": user.get("sub") if user else None,
        "reminders_enabled": REMINDERS_ENABLED
    })

@app.route("/parse_task", methods=["POST", "OPTIONS"])
def parse_task():
    if request.method == "OPTIONS":
        return "", 204
        
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        body = request.get_json() or {}
        text = body.get("text", "").lower().strip()
        if not text:
            return jsonify({"error": "text_required"}), 400
        
        # SMART DATE DETECTION
        deadline = None
        today = datetime.utcnow().date()
        
        if 'today' in text:
            deadline = today.strftime("%Y-%m-%d")
        elif 'tomorrow' in text:
            deadline = (today + timedelta(days=1)).strftime("%Y-%m-%d")
        elif 'next week' in text:
            deadline = (today + timedelta(days=7)).strftime("%Y-%m-%d")
        elif 'this week' in text or 'this weekend' in text:
            deadline = (today + timedelta(days=3)).strftime("%Y-%m-%d")
        else:
            # Look for specific dates like "dec 15" or "december 15"
            date_match = re.search(r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})', text)
            if date_match:
                month_abbr = date_match.group(1)
                day = int(date_match.group(2))
                months = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                         'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}
                month = months.get(month_abbr, today.month)
                year = today.year
                if month < today.month or (month == today.month and day < today.day):
                    year += 1
                deadline = f"{year}-{month:02d}-{day:02d}"
            else:
                deadline = (today + timedelta(days=7)).strftime("%Y-%m-%d")
        
        # SMARTER DURATION DETECTION
        duration_mins = 30
        
        if any(word in text for word in ['call', 'phone', 'ring', 'text', 'message']):
            duration_mins = 15
        elif any(word in text for word in ['study', 'learn', 'read', 'class']):
            duration_mins = 60
        elif any(word in text for word in ['assignment', 'homework', 'project']):
            duration_mins = 90
        elif any(word in text for word in ['exam', 'test', 'quiz']):
            duration_mins = 120
        elif any(word in text for word in ['meeting', 'appointment']):
            duration_mins = 45
        
        # Extract explicit duration
        time_patterns = [
            (r'(\d+)\s*(?:hour|hr|h)', 60),
            (r'(\d+)\s*(?:minute|min|m)', 1),
        ]
        for pattern, multiplier in time_patterns:
            match = re.search(pattern, text)
            if match:
                duration_mins = int(match.group(1)) * multiplier
                break
        
        # PRIORITY DETECTION
        priority = "Medium"
        if any(word in text for word in ['urgent', 'asap', 'important', 'critical']):
            priority = "High"
        elif any(word in text for word in ['whenever', 'someday', 'low']):
            priority = "Low"
        
        # SUBJECT DETECTION
        subject = "General"
        subject_keywords = {
            'math': 'Mathematics',
            'science': 'Science', 
            'english': 'English',
            'programming': 'Programming',
            'study': 'Study',
            'work': 'Work',
            'class': 'Study',
            'dance': 'Personal',
            'gym': 'Personal',
            'workout': 'Personal'
        }
        for keyword, detected_subject in subject_keywords.items():
            if keyword in text:
                subject = detected_subject
                break
        
        parsed = {
            "description": text,
            "duration_mins": duration_mins,
            "priority": priority, 
            "deadline": deadline,
            "subject": subject,
            "smart_detection": True
        }
            
        return jsonify(parsed)
    except Exception as e:
        app.logger.exception(f"Parse error: {e}")
        return jsonify({"error": "parsing_failed", "detail": str(e)}), 500

@app.route("/predict_class", methods=["POST", "OPTIONS"])
def predict_class():
    if request.method == "OPTIONS":
        return "", 204
        
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        body = request.get_json() or {}
        desc = body.get("description", "")
        if not desc:
            return jsonify({"error": "description_required"}), 400
        
        duration = int(body.get("duration_mins", 60))
        priority = body.get("priority", "Medium")
        pr_map = {"Low": 0, "Medium": 1, "High": 2}
        pr_enc = pr_map.get(priority, 1)
        
        if not all([VECT, SCALER, LABEL, MODEL]):
            # Fallback
            if duration > 120:
                pred_label = "Long_Study_Session"
            elif "assignment" in desc.lower():
                pred_label = "Assignment"
            elif "exam" in desc.lower():
                pred_label = "Exam_Preparation"
            else:
                pred_label = "General_Study"
            return jsonify({"predicted_label": pred_label, "note": "fallback"})
        
        x_text = VECT.transform([desc])
        x_num = SCALER.transform([[duration, pr_enc]])
        x_concat = np.concatenate([
            x_text.toarray()[0].astype(np.float32),
            np.asarray(x_num[0], dtype=np.float32)
        ])
        x_tensor = torch.tensor(x_concat, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            out = MODEL(x_tensor)
            pred_idx = int(out.argmax(dim=1).item())
            pred_label = LABEL.inverse_transform([pred_idx])[0]
        
        return jsonify({"predicted_label": pred_label})
    except Exception as e:
        app.logger.exception(f"Prediction error: {e}")
        return jsonify({"predicted_label": "General_Study", "note": "error_fallback"})

@app.route("/save_task", methods=["POST", "OPTIONS"])
def save_task():
    if request.method == "OPTIONS":
        return "", 204
        
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        data = request.get_json() or {}
        data["user_email"] = user.get("sub")
        data["created_at"] = datetime.utcnow().isoformat()
        data["status"] = "active"  # Default status
        
        global TASK_ID_COUNTER
        task_id = str(TASK_ID_COUNTER)
        TASK_ID_COUNTER += 1
        DEMO_TASKS[task_id] = data
        
        return jsonify({"status": "saved", "task_id": task_id})
    except Exception as e:
        return jsonify({"error": "save_failed", "detail": str(e)}), 500

@app.route("/get_tasks", methods=["GET"])
def get_tasks():
    """Get ACTIVE tasks only"""
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        user_email = user.get("sub")
        tasks = [
            {"id": task_id, **task_data} 
            for task_id, task_data in DEMO_TASKS.items() 
            if task_data.get("user_email") == user_email 
            and task_data.get("status") not in ["completed", "skipped"]
        ]
        return jsonify({"tasks": tasks})
    except Exception as e:
        return jsonify({"error": "fetch_failed", "detail": str(e)}), 500

@app.route("/get_completed_tasks", methods=["GET"])
def get_completed_tasks():
    """Get completed/skipped tasks"""
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        user_email = user.get("sub")
        completed = [
            {"id": task_id, **task_data} 
            for task_id, task_data in DEMO_TASKS.items() 
            if task_data.get("user_email") == user_email 
            and task_data.get("status") in ["completed", "skipped"]
        ]
        return jsonify({"tasks": completed})
    except Exception as e:
        return jsonify({"error": "fetch_failed", "detail": str(e)}), 500

# -------------------------
# Smart reminder endpoints
# -------------------------
@app.route("/schedule_reminder", methods=["POST", "OPTIONS"])
def schedule_reminder():
    if request.method == "OPTIONS":
        return "", 204
    
    if not REMINDERS_ENABLED:
        return jsonify({"error": "reminders_disabled"}), 503
    
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        data = request.get_json()
        reminder_time = reminder_scheduler.schedule_task_reminder(
            task_id=data["task_id"],
            task_data=data["task_data"],
            user_email=user.get("sub"),
            user_phone=data.get("user_phone")
        )
        return jsonify({"status": "scheduled", "reminder_time": reminder_time.isoformat()})
    except Exception as e:
        return jsonify({"error": "scheduling_failed", "detail": str(e)}), 500

@app.route("/complete_task", methods=["POST", "OPTIONS"])
def complete_task():
    if request.method == "OPTIONS":
        return "", 204
    
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    try:
        data = request.get_json()
        task_id = data.get("task_id")
        completed = data.get("completed", True)
        
        # Mark in storage
        if task_id in DEMO_TASKS:
            DEMO_TASKS[task_id]["status"] = "completed" if completed else "skipped"
            DEMO_TASKS[task_id]["completed_at"] = datetime.utcnow().isoformat()
        
        # Train RL agent
        if REMINDERS_ENABLED:
            reminder_scheduler.mark_task_completed(
                task_id=task_id,
                completed=completed,
                delay_hours=data.get("delay_hours", 0)
            )
        
        return jsonify({"status": "updated"})
    except Exception as e:
        return jsonify({"error": "update_failed", "detail": str(e)}), 500

@app.route("/pending_reminders", methods=["GET"])
def pending_reminders():
    if not REMINDERS_ENABLED:
        return jsonify({"pending_reminders": [], "count": 0})
    
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    user_email = user.get("sub")
    pending = [
        {
            "task_id": tid,
            "description": r["task_data"]["description"],
            "reminder_time": r["reminder_time"],
            "priority": r["task_data"]["priority"]
        }
        for tid, r in reminder_scheduler.scheduled_reminders.items()
        if r["user_email"] == user_email and not r["sent"]
    ]
    return jsonify({"pending_reminders": pending, "count": len(pending)})

@app.route("/user_stats", methods=["GET"])
def user_stats():
    if not REMINDERS_ENABLED:
        return jsonify({"error": "reminders_disabled"}), 503
    
    user = get_current_user(request)
    if not user:
        return jsonify({"error": "unauthorized"}), 401
    
    hist = reminder_scheduler.get_user_history(user.get("sub"))
    effectiveness = hist.get("reminder_effectiveness", {})
    best_times = [
        {
            "reminder_mins_before": int(t),
            "success_rate": s["completed"] / s["total"],
            "total_uses": s["total"]
        }
        for t, s in effectiveness.items() if s["total"] > 0
    ]
    best_times.sort(key=lambda x: x["success_rate"], reverse=True)
    
    return jsonify({
        "completion_rate": hist["completion_rate"],
        "total_tasks": hist["total_tasks"],
        "completed_tasks": hist["completed_tasks"],
        "best_reminder_times": best_times[:5],
        "rl_epsilon": reminder_scheduler.rl_agent.epsilon,
        "rl_training_steps": reminder_scheduler.rl_agent.steps
    })

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    debug_flag = os.getenv("FLASK_DEBUG", "1") == "1"
    port = int(os.getenv("PORT", 5001))
    
    app.logger.info(f"🚀 Starting AI Study Planner on port {port}")
    app.logger.info(f"✅ Reminders: {'Enabled' if REMINDERS_ENABLED else 'Disabled'}")
    
    app.run(host="0.0.0.0", port=port, debug=debug_flag)