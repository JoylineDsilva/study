# backend/intelligent_dataset_generator.py
"""
Intelligent Dataset Generator for "AI Study Planner & Smart Task Assistant"

Generates synthetic examples that mimic the pipeline:
  1) Raw user request (natural language)  -- Agentic LLM input
  2) Extracted structured fields          -- Agentic LLM extraction (simulated)
  3) DL label/classification              -- Deep Learning label (simulated)
  4) RL scheduler outputs & state         -- RL scheduling decision (simulated)

Outputs a CSV/JSON with:
  id,
  user_id,
  created_at,
  raw_text,
  extracted_description,
  extracted_duration_mins,
  extracted_priority,
  extracted_deadline,
  subject,
  dl_label,
  estimated_difficulty,
  user_productivity_profile,         # categorical
  avg_available_hours_per_day,
  past_success_rate,
  rl_scheduled_date,
  rl_start_hour,
  rl_end_hour,
  rl_slot_length_mins,
  rl_reward_estimate,
  status,                             # planned / completed / skipped
  feedback                              # simulated later feedback or empty
"""

import argparse
import csv
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Subjects and realistic templates that reflect your project
SUBJECTS = [
    "Machine Learning",
    "DSA",
    "Databases",
    "Reinforcement Learning",
    "Web Dev",
    "Project",
    "Personal",
    "Work",
    "Data Visualization",
    "Algorithms"
]

# Natural language request templates (user utterances)
USER_TEMPLATES = [
    "Plan my study time for {subject} and complete the task: {task_desc}.",
    "I need to finish '{task_desc}' for {subject} by {deadline}. Schedule it for me.",
    "Help me prepare: {task_desc} in {subject}. I have about {available_hours} hours today.",
    "Remind me to {task_desc} for {subject} — it's important.",
    "Create a study plan to cover {task_desc} and related materials in {subject}.",
    "I must complete {task_desc} (takes ~{duration} mins). Fit it into my schedule.",
    "Allocate time for {task_desc} on {deadline}: {subject}.",
    "Urgent: {task_desc} in {subject}. Please prioritize it."
]

# Task description templates for subjects (to make natural descriptions)
TASK_TEMPLATES = {
    "Machine Learning": [
        "finish classification lab",
        "clean and preprocess dataset",
        "tune hyperparameters of CNN",
        "write report on model evaluation",
        "implement data augmentation pipeline"
    ],
    "DSA": [
        "solve arrays and pointers problems",
        "practice LeetCode medium problems",
        "implement quicksort and test",
        "revise dynamic programming templates"
    ],
    "Databases": [
        "optimize join queries",
        "design schema for new feature",
        "write migration scripts",
        "benchmark read/write performance"
    ],
    "Reinforcement Learning": [
        "read paper on policy gradients",
        "train Q-learning agent on env",
        "experiment with reward shaping",
        "build RL environment wrapper"
    ],
    "Web Dev": [
        "fix bug in authentication flow",
        "implement responsive navbar",
        "write integration tests for API",
        "improve frontend performance"
    ],
    "Project": [
        "prepare demo for stakeholders",
        "finalize project report",
        "integrate payment gateway",
        "complete end-to-end tests"
    ],
    "Personal": [
        "pay electricity bill",
        "buy groceries for the week",
        "call Mom",
        "book dentist appointment"
    ],
    "Work": [
        "prepare slides for client meeting",
        "finish code review backlog",
        "deploy hotfix to production",
        "write project status update"
    ],
    "Data Visualization": [
        "create dashboard for monthly KPIs",
        "design charts for user retention analysis",
        "clean data for visualization"
    ],
    "Algorithms": [
        "study Dijkstra and practice problems",
        "implement binary heap",
        "optimize pathfinding routine"
    ]
}

PRIORITY_CHOICES = ["Low", "Medium", "High"]
DL_LABELS = ["Study", "Work", "Personal", "Urgent", "Non-urgent"]
STATUS_CHOICES = ["planned", "completed", "skipped"]

def pick_deadline(base_date: datetime, max_days=30):
    """Return a date string YYYY-MM-DD within base_date + [0, max_days]."""
    d = base_date + timedelta(days=random.randint(0, max_days))
    return d.strftime("%Y-%m-%d")

def simulate_agentic_extraction(raw_text: str, now: datetime):
    """
    Very simple / deterministic extraction logic to simulate an LLM
    parsing the user's raw_text. This is *not* a true LLM, but produces
    structured fields that look like the LLM would extract.
    """
    # defaults
    duration = None
    priority = "Medium"
    deadline = None
    subject = None
    description = None

    # Heuristics based on keywords
    text = raw_text.lower()

    # Subject detection (from SUBJECTS list)
    for s in SUBJECTS:
        if s.lower() in text:
            subject = s
            break

    # Deadline detection: if 'by YYYY-MM-DD' or 'on YYYY-MM-DD' present (we sometimes insert such)
    import re
    date_match = re.search(r'(\d{4}-\d{2}-\d{2})', raw_text)
    if date_match:
        deadline = date_match.group(1)
    else:
        # pick a near deadline with higher probability for urgent keywords
        if "urgent" in text or "important" in text or "must" in text or "due" in text:
            deadline = pick_deadline(now, max_days=3)
            priority = "High"
        else:
            deadline = pick_deadline(now, max_days=14)

    # Duration detection (if explicit e.g., "~30 mins" we could parse; otherwise estimate)
    dur_match = re.search(r'~?(\d{1,3})\s*(mins|minutes|min)', raw_text)
    if dur_match:
        duration = int(dur_match.group(1))
    else:
        # rough estimate from keywords
        if "paper" in text or "report" in text or "project" in text:
            duration = random.choice([90, 120, 180, 240])
        elif "practice" in text or "solve" in text or "implement" in text:
            duration = random.choice([30, 45, 60, 90])
        elif "pay" in text or "call" in text or "buy" in text:
            duration = random.choice([10, 15, 20, 30])
        else:
            duration = random.choice([30, 45, 60])

    # Priority heuristics
    if "urgent" in text or "asap" in text or "must" in text or "important" in text:
        priority = "High"
    elif "whenever" in text or "later" in text:
        priority = "Low"

    # Description: extract quoted segments or form from text
    quote_match = re.search(r"'([^']+)'", raw_text)
    if quote_match:
        description = quote_match.group(1)
    else:
        # try to take phrase after colon or after 'task:' etc.
        after_colon = raw_text.split(":", 1)
        if len(after_colon) > 1 and len(after_colon[1].strip()) < 120:
            description = after_colon[1].strip()
        else:
            # fallback: use raw_text but trim
            description = raw_text.strip()

    # Ensure subject exist: if none found, try to infer from description words
    if subject is None:
        for subj, templates in TASK_TEMPLATES.items():
            for sample in templates:
                if sample.split()[0] in description.lower() or sample in description.lower():
                    subject = subj
                    break
            if subject:
                break
    if subject is None:
        subject = random.choice(SUBJECTS)

    return {
        "extracted_description": description,
        "extracted_duration_mins": int(duration),
        "extracted_priority": priority,
        "extracted_deadline": deadline,
        "subject": subject
    }

def simulate_deep_learning_label(extracted):
    """
    Simulate a DL classifier mapping structured fields to labels.
    Real model would look at text + context; here we use heuristics.
    """
    desc = extracted["extracted_description"].lower()
    subj = extracted["subject"]
    priority = extracted["extracted_priority"]

    # Urgent triggers
    if "pay" in desc or "due" in desc or "submit" in desc or "urgent" in desc or priority == "High":
        return "Urgent"

    # Personal tasks
    if subj == "Personal" or any(w in desc for w in ["call", "buy", "pay", "appointment", "groceries"]):
        return "Personal"

    # Study tasks
    if subj in ["Machine Learning", "DSA", "Reinforcement Learning", "Algorithms", "Data Visualization"]:
        return "Study"

    # Work or Project
    if subj in ["Work", "Web Dev", "Databases", "Project"]:
        return "Work"

    # Fallback
    return random.choice(DL_LABELS)

def simulate_user_profile(user_id):
    """Simulate simple user profiles for RL state."""
    # productivity profile: morning/evening/afternoon/mixed
    profiles = ["morning", "afternoon", "evening", "mixed"]
    profile = random.choices(profiles, weights=[0.3,0.25,0.25,0.2])[0]
    avg_hours = random.choice([1,2,3,4,5,6])  # avg free hours per day
    past_success_rate = round(random.uniform(0.4, 0.95), 2)
    avg_session_length = random.choice([30,45,60,90,120])
    return {
        "user_productivity_profile": profile,
        "avg_available_hours_per_day": avg_hours,
        "past_success_rate": past_success_rate,
        "avg_session_length_mins": avg_session_length
    }

def simulate_rl_scheduler(extracted, user_profile, now):
    """
    Very basic RL-like scheduling policy simulation:
      - Use user productivity profile to pick preferred slots (hour of day)
      - Try to fit the task in the next available day <= deadline
      - Reward estimate is higher for earlier scheduling and higher priority
    """
    deadline_dt = datetime.strptime(extracted["extracted_deadline"], "%Y-%m-%d")
    duration = extracted["extracted_duration_mins"]
    priority = extracted["extracted_priority"]
    subject = extracted["subject"]

    # Preferred hour mapping
    pref = user_profile["user_productivity_profile"]
    if pref == "morning":
        candidate_hours = list(range(7, 11))   # 7-10
    elif pref == "afternoon":
        candidate_hours = list(range(12, 17))  # 12-16
    elif pref == "evening":
        candidate_hours = list(range(18, 22))  # 18-21
    else:
        candidate_hours = list(range(9, 20))

    # Choose scheduled date: as soon as possible but before deadline
    days_until_deadline = (deadline_dt.date() - now.date()).days
    if days_until_deadline < 0:
        # deadline passed: schedule ASAP today or tomorrow
        schedule_day = now + timedelta(days=0)
    else:
        # bias towards earlier days for high priority
        day_offset = 0 if priority == "High" else random.randint(0, min(3, max(0, days_until_deadline)))
        schedule_day = now + timedelta(days=day_offset)

    # start hour choose from candidate_hours
    start_hour = random.choice(candidate_hours)
    # round duration to nearest 15 mins
    slot_len = int((duration + 14) // 15 * 15)
    end_hour = start_hour + slot_len // 60
    # if ends after 23, push earlier
    if end_hour > 23:
        start_hour = max(6, 23 - (slot_len // 60))
        end_hour = start_hour + slot_len // 60

    # reward estimate: simple heuristic
    priority_score = {"Low": 0.5, "Medium": 1.0, "High": 1.6}[priority]
    recency_score = max(0, (7 - (schedule_day - now).days) / 7)  # more if earlier
    difficulty = random.choice(["easy", "medium", "hard"])
    difficulty_score = {"easy": 0.8, "medium": 1.0, "hard": 1.3}[difficulty]
    reward_estimate = round(priority_score * recency_score * difficulty_score * user_profile["past_success_rate"], 3)

    return {
        "rl_scheduled_date": schedule_day.strftime("%Y-%m-%d"),
        "rl_start_hour": start_hour,
        "rl_end_hour": end_hour,
        "rl_slot_length_mins": slot_len,
        "rl_reward_estimate": reward_estimate,
        "estimated_difficulty": difficulty
    }

def generate_example(i, base_date, user_id=None):
    """Create one example that goes through the simulated pipeline."""
    # pick subject and a task description template
    subject = random.choice(SUBJECTS)
    task_desc = random.choice(TASK_TEMPLATES[subject])

    # sometimes add explicit duration or deadline tokens to mimic user text
    include_duration = random.random() < 0.25
    include_deadline = random.random() < 0.4
    include_urgent = random.random() < 0.12

    # Generate synthetic user raw text
    template = random.choice(USER_TEMPLATES)
    available_hours = random.choice([1,2,3,4,5])
    explicit_duration = random.choice([15,30,45,60,90,120])
    explicit_deadline = pick_deadline(base_date, max_days=14)

    raw_text = template.format(
        subject=subject,
        task_desc=task_desc,
        available_hours=available_hours,
        duration=explicit_duration,
        deadline=explicit_deadline
    )

    # Add "urgent" occasionally
    if include_urgent:
        raw_text = "Urgent: " + raw_text

    # add explicit duration mention sometimes
    if include_duration:
        raw_text += f" (~{explicit_duration} mins)"

    # add explicit deadline sometimes
    if include_deadline and "YYYY" not in raw_text:
        raw_text += f" by {explicit_deadline}"

    # Simulate user id
    uid = user_id if user_id is not None else random.randint(1, 120)

    # Agentic extraction
    extracted = simulate_agentic_extraction(raw_text, base_date)

    # Deep Learning label (simulate)
    dl_label = simulate_deep_learning_label(extracted)

    # User profile for RL
    user_profile = simulate_user_profile(uid)

    # RL scheduler
    rl = simulate_rl_scheduler(extracted, user_profile, base_date)

    # Simulate status and feedback for some portion
    status = random.choices(STATUS_CHOICES, weights=[0.6, 0.3, 0.1])[0]
    feedback = ""
    if status == "completed":
        feedback = random.choice(["worked well", "not effective", "too long", "just right", "productive"])
    elif status == "skipped":
        feedback = random.choice(["ran out of time", "not relevant", "postponed"])
    else:
        feedback = ""

    example = {
        "id": i,
        "user_id": uid,
        "created_at": base_date.strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_text": raw_text,
        "extracted_description": extracted["extracted_description"],
        "extracted_duration_mins": extracted["extracted_duration_mins"],
        "extracted_priority": extracted["extracted_priority"],
        "extracted_deadline": extracted["extracted_deadline"],
        "subject": extracted["subject"],
        "dl_label": dl_label,
        "estimated_difficulty": rl["estimated_difficulty"],
        "user_productivity_profile": user_profile["user_productivity_profile"],
        "avg_available_hours_per_day": user_profile["avg_available_hours_per_day"],
        "past_success_rate": user_profile["past_success_rate"],
        "avg_session_length_mins": user_profile["avg_session_length_mins"],
        "rl_scheduled_date": rl["rl_scheduled_date"],
        "rl_start_hour": rl["rl_start_hour"],
        "rl_end_hour": rl["rl_end_hour"],
        "rl_slot_length_mins": rl["rl_slot_length_mins"],
        "rl_reward_estimate": rl["rl_reward_estimate"],
        "status": status,
        "feedback": feedback
    }
    return example

def write_csv(out_path: Path, rows, fieldnames):
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {len(rows)} rows to {out_path}")

def write_json(out_path: Path, rows):
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(rows)} rows to {out_path} (json)")

def main(args):
    random.seed(RANDOM_SEED + args.seed_offset)  # allow reproducible offsets
    base_date = datetime.now() if not args.fixed_date else datetime.strptime(args.fixed_date, "%Y-%m-%dT%H:%M:%S")

    rows = []
    for i in range(1, args.n + 1):
        rows.append(generate_example(i, base_date))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / args.filename
    fieldnames = list(rows[0].keys())
    write_csv(csv_path, rows, fieldnames)
    if args.json:
        json_path = out_dir / (args.filename.rsplit('.',1)[0] + ".json")
        write_json(json_path, rows)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate intelligent synthetic dataset for AI Study Planner")
    parser.add_argument("--n", type=int, default=1000, help="number of examples to generate")
    parser.add_argument("--out-dir", type=str, default="./data", help="output directory")
    parser.add_argument("--filename", type=str, default="intelligent_tasks.csv", help="csv filename")
    parser.add_argument("--json", action="store_true", help="also write json")
    parser.add_argument("--fixed-date", type=str, default="", help="fix the 'now' base date (format: YYYY-MM-DDTHH:MM:SS)")
    parser.add_argument("--seed-offset", type=int, default=0, help="add offset to seed for varied runs")
    args = parser.parse_args()

    # If fixed-date empty, we use current date/time; pass e.g. --fixed-date 2025-11-18T08:00:00
    if args.fixed_date == "":
        args.fixed_date = None

    main(args)
