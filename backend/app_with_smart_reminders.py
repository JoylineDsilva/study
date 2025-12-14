# app_with_smart_reminders.py
"""
Enhanced Flask backend with Smart Notification & RL Reminders
Add these endpoints to your existing app.py
"""

from flask import Flask, request, jsonify
from smart_notification_system import SmartReminderScheduler
import threading

# Initialize the smart reminder scheduler globally
reminder_scheduler = SmartReminderScheduler()

def init_reminder_system(app):
    """Initialize reminder system with Flask app"""
    
    @app.before_first_request
    def start_reminder_scheduler():
        """Start the reminder scheduler when app starts"""
        reminder_scheduler.start_scheduler()
        app.logger.info("✅ Smart reminder scheduler started")
    
    @app.route("/schedule_reminder", methods=["POST", "OPTIONS"])
    def schedule_reminder():
        """
        Schedule a smart reminder for a task
        
        POST body:
        {
            "task_id": "task_123",
            "task_data": {
                "description": "Call mom",
                "duration_mins": 20,
                "priority": "High",
                "deadline": "2025-12-15",
                "subject": "Personal"
            },
            "user_phone": "+1234567890",  # optional
            "device_token": "firebase_token"  # optional
        }
        """
        if request.method == "OPTIONS":
            return "", 204
        
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "unauthorized"}), 401
        
        try:
            data = request.get_json()
            task_id = data.get("task_id")
            task_data = data.get("task_data")
            user_phone = data.get("user_phone")
            device_token = data.get("device_token")
            
            if not task_id or not task_data:
                return jsonify({"error": "task_id and task_data required"}), 400
            
            # Schedule the reminder
            reminder_time = reminder_scheduler.schedule_task_reminder(
                task_id=task_id,
                task_data=task_data,
                user_email=user.get("sub"),
                user_phone=user_phone,
                device_token=device_token
            )
            
            return jsonify({
                "status": "scheduled",
                "task_id": task_id,
                "reminder_time": reminder_time.isoformat(),
                "message": "Smart reminder scheduled using RL optimization"
            })
            
        except Exception as e:
            app.logger.exception(f"Error scheduling reminder: {e}")
            return jsonify({"error": "scheduling_failed", "detail": str(e)}), 500
    
    @app.route("/complete_task", methods=["POST", "OPTIONS"])
    def complete_task():
        """
        Mark a task as completed (trains RL agent)
        
        POST body:
        {
            "task_id": "task_123",
            "completed": true,
            "delay_hours": 0.5  # optional, if completed late
        }
        """
        if request.method == "OPTIONS":
            return "", 204
        
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "unauthorized"}), 401
        
        try:
            data = request.get_json()
            task_id = data.get("task_id")
            completed = data.get("completed", True)
            delay_hours = data.get("delay_hours", 0)
            
            if not task_id:
                return jsonify({"error": "task_id required"}), 400
            
            # Update RL agent with feedback
            reminder_scheduler.mark_task_completed(
                task_id=task_id,
                completed=completed,
                delay_hours=delay_hours
            )
            
            return jsonify({
                "status": "updated",
                "task_id": task_id,
                "message": "RL agent trained with your completion feedback"
            })
            
        except Exception as e:
            app.logger.exception(f"Error marking task complete: {e}")
            return jsonify({"error": "update_failed", "detail": str(e)}), 500
    
    @app.route("/user_stats", methods=["GET"])
    def get_user_stats():
        """Get user's reminder statistics and RL performance"""
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "unauthorized"}), 401
        
        user_email = user.get("sub")
        user_hist = reminder_scheduler.get_user_history(user_email)
        
        # Calculate best reminder times
        effectiveness = user_hist.get("reminder_effectiveness", {})
        best_times = []
        for time_mins, stats in effectiveness.items():
            if stats["total"] > 0:
                success_rate = stats["completed"] / stats["total"]
                best_times.append({
                    "reminder_mins_before": int(time_mins),
                    "success_rate": success_rate,
                    "total_uses": stats["total"]
                })
        
        best_times.sort(key=lambda x: x["success_rate"], reverse=True)
        
        return jsonify({
            "completion_rate": user_hist.get("completion_rate", 0),
            "total_tasks": user_hist.get("total_tasks", 0),
            "completed_tasks": user_hist.get("completed_tasks", 0),
            "best_reminder_times": best_times[:5],  # top 5
            "rl_epsilon": reminder_scheduler.rl_agent.epsilon,
            "rl_training_steps": reminder_scheduler.rl_agent.steps
        })
    
    @app.route("/pending_reminders", methods=["GET"])
    def get_pending_reminders():
        """Get all pending reminders for current user"""
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "unauthorized"}), 401
        
        user_email = user.get("sub")
        pending = []
        
        for task_id, reminder in reminder_scheduler.scheduled_reminders.items():
            if reminder["user_email"] == user_email and not reminder["sent"]:
                pending.append({
                    "task_id": task_id,
                    "description": reminder["task_data"].get("description"),
                    "reminder_time": reminder["reminder_time"],
                    "priority": reminder["task_data"].get("priority")
                })
        
        return jsonify({
            "pending_reminders": pending,
            "count": len(pending)
        })
    
    return app


# ============================================================================
# INTEGRATION WITH YOUR EXISTING app.py
# ============================================================================

"""
TO INTEGRATE WITH YOUR EXISTING app.py:

1. Add at the top:
   from smart_notification_system import SmartReminderScheduler
   reminder_scheduler = SmartReminderScheduler()

2. After creating Flask app, call:
   init_reminder_system(app)

3. Modify your /save_task endpoint to also schedule reminder:
   
   @app.route("/save_task", methods=["POST"])
   def save_task():
       # ... existing code ...
       
       # After saving task, schedule reminder
       user_phone = body.get("user_phone")  # get from request
       reminder_scheduler.schedule_task_reminder(
           task_id=task_id,
           task_data=data,
           user_email=user.get("sub"),
           user_phone=user_phone
       )
       
       return jsonify({"status": "saved", "task_id": task_id})

4. Add environment variables to .env:
   TWILIO_ACCOUNT_SID=your_sid
   TWILIO_AUTH_TOKEN=your_token
   TWILIO_PHONE_NUMBER=your_number

5. Install dependencies:
   pip install twilio firebase-admin
"""

# ============================================================================
# COMPLETE EXAMPLE: Modified save_task endpoint
# ============================================================================

def enhanced_save_task(app, reminder_scheduler):
    """Example of enhanced save_task with auto reminder scheduling"""
    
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
            
            # Save to memory (your existing code)
            global TASK_ID_COUNTER
            task_id = str(TASK_ID_COUNTER)
            TASK_ID_COUNTER += 1
            DEMO_TASKS[task_id] = data
            
            # 🆕 NEW: Schedule smart reminder automatically
            user_phone = data.get("user_phone")  # Client can optionally provide
            if user_phone or True:  # Always schedule (can use simulated notifications)
                reminder_time = reminder_scheduler.schedule_task_reminder(
                    task_id=task_id,
                    task_data=data,
                    user_email=user.get("sub"),
                    user_phone=user_phone
                )
                
                return jsonify({
                    "status": "saved",
                    "task_id": task_id,
                    "storage": "memory",
                    "reminder_scheduled": True,
                    "reminder_time": reminder_time.isoformat(),
                    "message": "Task saved and smart reminder scheduled! 🤖"
                })
            
            return jsonify({"status": "saved", "task_id": task_id, "storage": "memory"})
            
        except Exception as e:
            app.logger.exception(f"Save error: {e}")
            return jsonify({"error": "save_failed", "detail": str(e)}), 500
    
    return save_task