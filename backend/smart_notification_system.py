# smart_notification_system.py
"""
Smart Notification & RL-based Reminder System
- Sends notifications at scheduled times (SMS/Email/Push)
- Uses RL to learn optimal reminder timing
- Tracks completion patterns to improve scheduling
"""

import os
import json
import time
import threading
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from collections import deque
import random

# For notifications (choose based on your needs)
# pip install twilio  # For SMS
# pip install firebase-admin  # For push notifications
# pip install sendgrid  # For email

try:
    from twilio.rest import Client as TwilioClient
    TWILIO_AVAILABLE = True
except:
    TWILIO_AVAILABLE = False
    print("⚠️ Twilio not installed. SMS disabled. Install: pip install twilio")

try:
    import firebase_admin
    from firebase_admin import messaging
    FIREBASE_AVAILABLE = True
except:
    FIREBASE_AVAILABLE = False
    print("⚠️ Firebase not installed. Push notifications disabled.")


# ============================================================================
# NOTIFICATION HANDLERS
# ============================================================================

class NotificationManager:
    """Handles multiple notification channels"""
    
    def __init__(self):
        self.twilio_client = None
        self.setup_twilio()
    
    def setup_twilio(self):
        """Setup Twilio for SMS"""
        account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        self.twilio_from = os.getenv("TWILIO_PHONE_NUMBER")
        
        if account_sid and auth_token and TWILIO_AVAILABLE:
            self.twilio_client = TwilioClient(account_sid, auth_token)
            print("✅ Twilio SMS enabled")
        else:
            print("⚠️ Twilio not configured (set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER)")
    
    def send_sms(self, to_phone: str, message: str):
        """Send SMS notification"""
        if not self.twilio_client:
            print(f"📱 [SMS SIMULATION] To: {to_phone}")
            print(f"   Message: {message}")
            return {"status": "simulated", "method": "sms"}
        
        try:
            msg = self.twilio_client.messages.create(
                body=message,
                from_=self.twilio_from,
                to=to_phone
            )
            print(f"✅ SMS sent to {to_phone}: {msg.sid}")
            return {"status": "sent", "sid": msg.sid, "method": "sms"}
        except Exception as e:
            print(f"❌ SMS failed: {e}")
            return {"status": "failed", "error": str(e), "method": "sms"}
    
    def send_push_notification(self, device_token: str, title: str, body: str):
        """Send push notification via Firebase"""
        if not FIREBASE_AVAILABLE:
            print(f"📲 [PUSH SIMULATION]")
            print(f"   Title: {title}")
            print(f"   Body: {body}")
            return {"status": "simulated", "method": "push"}
        
        try:
            message = messaging.Message(
                notification=messaging.Notification(title=title, body=body),
                token=device_token
            )
            response = messaging.send(message)
            print(f"✅ Push notification sent: {response}")
            return {"status": "sent", "response": response, "method": "push"}
        except Exception as e:
            print(f"❌ Push notification failed: {e}")
            return {"status": "failed", "error": str(e), "method": "push"}
    
    def send_email(self, to_email: str, subject: str, body: str):
        """Send email notification (simplified - add SendGrid/SMTP)"""
        print(f"📧 [EMAIL SIMULATION]")
        print(f"   To: {to_email}")
        print(f"   Subject: {subject}")
        print(f"   Body: {body}")
        return {"status": "simulated", "method": "email"}


# ============================================================================
# RL-BASED REMINDER TIMING OPTIMIZER
# ============================================================================

class ReminderTimingDQN(nn.Module):
    """DQN that learns optimal reminder timing before task deadline"""
    
    def __init__(self, state_dim=10, action_dim=8):
        """
        action_dim: number of reminder time options
        e.g., [5min, 15min, 30min, 1hr, 2hr, 6hr, 12hr, 24hr] before task
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    
    def forward(self, x):
        return self.net(x)


class ReminderRLAgent:
    """RL Agent that learns when to send reminders for maximum completion"""
    
    def __init__(self, state_dim=10, action_dim=8):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.model = ReminderTimingDQN(state_dim, action_dim).to(self.device)
        self.target = ReminderTimingDQN(state_dim, action_dim).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = deque(maxlen=10000)
        self.gamma = 0.95
        self.epsilon = 0.3
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.batch_size = 32
        self.update_target_every = 100
        self.steps = 0
        
        # Action space: reminder timings in minutes before task
        self.reminder_times = [5, 15, 30, 60, 120, 360, 720, 1440]  # 5min to 24hrs
        
        self.checkpoint_path = "reminder_rl_agent.pth"
        self.load_checkpoint()
    
    def get_state_vector(self, task_data: dict, user_history: dict) -> np.ndarray:
        """Create state vector from task and user history"""
        # Task features
        priority_map = {"Low": 0, "Medium": 1, "High": 2}
        priority = priority_map.get(task_data.get("priority", "Medium"), 1)
        duration = task_data.get("duration_mins", 60)
        
        # Time until deadline (normalized)
        deadline_str = task_data.get("deadline")
        if deadline_str:
            try:
                deadline = datetime.strptime(deadline_str, "%Y-%m-%d")
                hours_until = (deadline - datetime.now()).total_seconds() / 3600
                hours_until = max(0, min(hours_until, 720))  # cap at 30 days
            except:
                hours_until = 168  # default 1 week
        else:
            hours_until = 168
        
        # User pattern features
        completion_rate = user_history.get("completion_rate", 0.5)
        avg_delay = user_history.get("avg_delay_hours", 0)
        preferred_reminder_time = user_history.get("best_reminder_time_mins", 60)
        
        # Time of day features (user might be more responsive at certain times)
        current_hour = datetime.now().hour
        is_morning = 1 if 6 <= current_hour < 12 else 0
        is_afternoon = 1 if 12 <= current_hour < 18 else 0
        is_evening = 1 if 18 <= current_hour < 22 else 0
        
        state = np.array([
            priority / 2.0,  # normalized
            duration / 240.0,  # normalized
            hours_until / 720.0,  # normalized
            completion_rate,
            avg_delay / 24.0,  # normalized
            preferred_reminder_time / 1440.0,  # normalized
            is_morning,
            is_afternoon,
            is_evening,
            user_history.get("response_rate_last_week", 0.5)
        ], dtype=np.float32)
        
        return state
    
    def select_reminder_time(self, task_data: dict, user_history: dict) -> int:
        """Select optimal reminder time (in minutes before task)"""
        state = self.get_state_vector(task_data, user_history)
        
        if random.random() < self.epsilon:
            # Explore: random reminder time
            action_idx = random.randint(0, self.action_dim - 1)
        else:
            # Exploit: use learned policy
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.model(state_tensor)
            action_idx = q_values.argmax().item()
        
        return self.reminder_times[action_idx]
    
    def store_experience(self, state, action_idx, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action_idx, reward, next_state, done))
    
    def train_step(self):
        """Train the RL agent"""
        if len(self.memory) < self.batch_size:
            return None
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)
        
        # Loss and optimization
        loss = nn.functional.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target.load_state_dict(self.model.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def update_from_feedback(self, task_data: dict, user_history: dict, 
                            reminder_time_used: int, was_completed: bool, 
                            delay_hours: float = 0):
        """Update agent based on task completion feedback"""
        state = self.get_state_vector(task_data, user_history)
        action_idx = self.reminder_times.index(reminder_time_used)
        
        # Reward calculation
        if was_completed:
            # Positive reward, bonus for completing on time
            reward = 1.0 + max(0, 0.5 - delay_hours / 24.0)
        else:
            # Negative reward for not completing
            reward = -0.5
        
        # Create next state (simplified - in practice, fetch actual next state)
        next_state = state.copy()
        done = True  # task is finished
        
        self.store_experience(state, action_idx, reward, next_state, done)
        loss = self.train_step()
        
        if loss is not None:
            print(f"🧠 RL Agent trained | Loss: {loss:.4f} | Epsilon: {self.epsilon:.3f}")
    
    def save_checkpoint(self):
        """Save model checkpoint"""
        torch.save({
            'model': self.model.state_dict(),
            'target': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps
        }, self.checkpoint_path)
        print(f"💾 RL checkpoint saved: {self.checkpoint_path}")
    
    def load_checkpoint(self):
        """Load model checkpoint"""
        if Path(self.checkpoint_path).exists():
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
            self.target.load_state_dict(checkpoint['target'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.epsilon = checkpoint['epsilon']
            self.steps = checkpoint['steps']
            print(f"✅ RL checkpoint loaded: {self.checkpoint_path}")


# ============================================================================
# SMART REMINDER SCHEDULER
# ============================================================================

class SmartReminderScheduler:
    """Manages scheduled reminders with RL optimization"""
    
    def __init__(self):
        self.notification_mgr = NotificationManager()
        self.rl_agent = ReminderRLAgent()
        self.scheduled_reminders = {}  # task_id -> reminder_data
        self.user_history = {}  # user_email -> history_dict
        self.scheduler_thread = None
        self.running = False
        
        self.history_file = "user_reminder_history.json"
        self.load_history()
    
    def load_history(self):
        """Load user reminder history"""
        if Path(self.history_file).exists():
            with open(self.history_file, 'r') as f:
                self.user_history = json.load(f)
            print(f"📊 Loaded history for {len(self.user_history)} users")
    
    def save_history(self):
        """Save user reminder history"""
        with open(self.history_file, 'w') as f:
            json.dump(self.user_history, f, indent=2)
    
    def get_user_history(self, user_email: str) -> dict:
        """Get or create user history"""
        if user_email not in self.user_history:
            self.user_history[user_email] = {
                "completion_rate": 0.5,
                "avg_delay_hours": 0,
                "best_reminder_time_mins": 60,
                "response_rate_last_week": 0.5,
                "total_tasks": 0,
                "completed_tasks": 0,
                "reminder_effectiveness": {}
            }
        return self.user_history[user_email]
    
    def schedule_task_reminder(self, task_id: str, task_data: dict, 
                              user_email: str, user_phone: str = None,
                              device_token: str = None):
        """Schedule a smart reminder for a task"""
        user_hist = self.get_user_history(user_email)
        
        # Let RL agent decide optimal reminder time
        reminder_mins_before = self.rl_agent.select_reminder_time(task_data, user_hist)
        
        # Calculate actual reminder datetime
        deadline_str = task_data.get("deadline")
        if deadline_str:
            try:
                deadline = datetime.strptime(deadline_str, "%Y-%m-%d")
                # Set reminder time
                reminder_time = deadline - timedelta(minutes=reminder_mins_before)
            except:
                # Fallback: remind in X hours from now
                reminder_time = datetime.now() + timedelta(minutes=reminder_mins_before)
        else:
            # No deadline: remind in X hours
            reminder_time = datetime.now() + timedelta(minutes=reminder_mins_before)
        
        # Store reminder info
        self.scheduled_reminders[task_id] = {
            "task_data": task_data,
            "user_email": user_email,
            "user_phone": user_phone,
            "device_token": device_token,
            "reminder_time": reminder_time.isoformat(),
            "reminder_mins_before": reminder_mins_before,
            "sent": False,
            "created_at": datetime.now().isoformat()
        }
        
        print(f"⏰ Reminder scheduled for task '{task_data.get('description', 'Untitled')}'")
        print(f"   Will remind at: {reminder_time.strftime('%Y-%m-%d %H:%M')}")
        print(f"   RL chose: {reminder_mins_before} minutes before deadline")
        
        return reminder_time
    
    def send_reminder(self, task_id: str):
        """Send the actual reminder"""
        reminder = self.scheduled_reminders.get(task_id)
        if not reminder or reminder["sent"]:
            return
        
        task_data = reminder["task_data"]
        message = f"⏰ Reminder: {task_data.get('description', 'Task reminder')}\n"
        message += f"Priority: {task_data.get('priority', 'Medium')}\n"
        message += f"Duration: {task_data.get('duration_mins', 60)} mins\n"
        
        deadline = task_data.get("deadline")
        if deadline:
            message += f"Deadline: {deadline}"
        
        # Send via available channels
        results = []
        
        if reminder.get("user_phone"):
            result = self.notification_mgr.send_sms(reminder["user_phone"], message)
            results.append(result)
        
        if reminder.get("device_token"):
            title = "📋 Task Reminder"
            result = self.notification_mgr.send_push_notification(
                reminder["device_token"], title, message
            )
            results.append(result)
        
        # Fallback: email simulation
        if not results:
            result = self.notification_mgr.send_email(
                reminder["user_email"],
                f"Task Reminder: {task_data.get('description', 'Task')}",
                message
            )
            results.append(result)
        
        reminder["sent"] = True
        reminder["sent_at"] = datetime.now().isoformat()
        reminder["send_results"] = results
        
        print(f"✅ Reminder sent for task: {task_data.get('description')}")
    
    def check_and_send_due_reminders(self):
        """Check for due reminders and send them"""
        now = datetime.now()
        
        for task_id, reminder in list(self.scheduled_reminders.items()):
            if reminder["sent"]:
                continue
            
            reminder_time = datetime.fromisoformat(reminder["reminder_time"])
            if now >= reminder_time:
                self.send_reminder(task_id)
    
    def start_scheduler(self):
        """Start background scheduler thread"""
        if self.running:
            print("⚠️ Scheduler already running")
            return
        
        self.running = True
        
        def scheduler_loop():
            print("🚀 Reminder scheduler started")
            while self.running:
                self.check_and_send_due_reminders()
                time.sleep(30)  # Check every 30 seconds
            print("🛑 Reminder scheduler stopped")
        
        self.scheduler_thread = threading.Thread(target=scheduler_loop, daemon=True)
        self.scheduler_thread.start()
    
    def stop_scheduler(self):
        """Stop scheduler thread"""
        self.running = False
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)
    
    def mark_task_completed(self, task_id: str, completed: bool = True, 
                           delay_hours: float = 0):
        """Mark task as completed and train RL agent"""
        reminder = self.scheduled_reminders.get(task_id)
        if not reminder:
            return
        
        task_data = reminder["task_data"]
        user_email = reminder["user_email"]
        user_hist = self.get_user_history(user_email)
        
        # Update user history
        user_hist["total_tasks"] += 1
        if completed:
            user_hist["completed_tasks"] += 1
        user_hist["completion_rate"] = user_hist["completed_tasks"] / user_hist["total_tasks"]
        
        # Track reminder effectiveness
        reminder_time = reminder["reminder_mins_before"]
        if reminder_time not in user_hist["reminder_effectiveness"]:
            user_hist["reminder_effectiveness"][reminder_time] = {"completed": 0, "total": 0}
        
        user_hist["reminder_effectiveness"][reminder_time]["total"] += 1
        if completed:
            user_hist["reminder_effectiveness"][reminder_time]["completed"] += 1
        
        # Update RL agent
        self.rl_agent.update_from_feedback(
            task_data, user_hist, reminder_time, completed, delay_hours
        )
        
        self.save_history()
        print(f"📊 User history updated. Completion rate: {user_hist['completion_rate']:.2%}")


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🤖 SMART NOTIFICATION & RL REMINDER SYSTEM")
    print("=" * 70)
    
    # Initialize
    scheduler = SmartReminderScheduler()
    scheduler.start_scheduler()
    
    # Example: Schedule a task reminder
    task_example = {
        "description": "Call mom at 12 PM",
        "duration_mins": 20,
        "priority": "High",
        "deadline": (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%d"),
        "subject": "Personal"
    }
    
    scheduler.schedule_task_reminder(
        task_id="task_001",
        task_data=task_example,
        user_email="user@example.com",
        user_phone="+1234567890",  # Your phone number
        device_token=None  # Firebase device token if available
    )
    
    print("\n💡 The system will:")
    print("1. Use RL to determine the best time to remind you")
    print("2. Send SMS/Push/Email at that optimal time")
    print("3. Learn from whether you completed the task")
    print("4. Improve future reminder timing based on your patterns")
    
    print("\n⚙️ Configuration needed in .env:")
    print("TWILIO_ACCOUNT_SID=your_account_sid")
    print("TWILIO_AUTH_TOKEN=your_auth_token")
    print("TWILIO_PHONE_NUMBER=your_twilio_number")
    
    # Keep running for demo
    try:
        print("\n⏳ Scheduler running... Press Ctrl+C to stop")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping scheduler...")
        scheduler.stop_scheduler()
        scheduler.rl_agent.save_checkpoint()
        print("✅ Shutdown complete")