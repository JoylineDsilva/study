"""
Enhanced Agentic AI with Smart Time Parsing and Auto-Scheduling
Parses natural language with times like "study science at 11:00am" or "call mom in the afternoon"
"""

import os
import json
import re
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
import requests

# Import the original Gemini functionality
try:
    from dotenv import load_dotenv
    load_dotenv()
except:
    pass

try:
    from google import genai as genai_new
except:
    genai_new = None

try:
    import google.generativeai as genai_legacy
except:
    genai_legacy = None

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class SmartTimeParser:
    """Parse natural language time expressions"""
    
    TIME_MAPPINGS = {
        'morning': (6, 12),
        'afternoon': (12, 17),
        'evening': (17, 21),
        'night': (21, 24),
        'noon': (12, 13),
        'midnight': (0, 1),
        'early morning': (5, 8),
        'late night': (22, 24),
    }
    
    @staticmethod
    def parse_time(text: str) -> Optional[Dict[str, Any]]:
        """
        Parse time from natural language
        Returns: {'hour': int, 'minute': int, 'time_str': str} or None
        """
        text_lower = text.lower()
        
        # Pattern 1: Explicit time like "11:00am", "2:30 PM", "14:00"
        time_pattern = r'(\d{1,2}):?(\d{2})?\s*(am|pm|a\.m\.|p\.m\.)?'
        match = re.search(time_pattern, text_lower)
        
        if match:
            hour = int(match.group(1))
            minute = int(match.group(2)) if match.group(2) else 0
            meridiem = match.group(3)
            
            # Convert to 24-hour format
            if meridiem and 'pm' in meridiem and hour != 12:
                hour += 12
            elif meridiem and 'am' in meridiem and hour == 12:
                hour = 0
                
            return {
                'hour': hour,
                'minute': minute,
                'time_str': f"{hour:02d}:{minute:02d}",
                'is_explicit': True
            }
        
        # Pattern 2: Time of day expressions
        for period, (start_hour, end_hour) in SmartTimeParser.TIME_MAPPINGS.items():
            if period in text_lower:
                # Use middle of the time range
                hour = (start_hour + end_hour) // 2
                return {
                    'hour': hour,
                    'minute': 0,
                    'time_str': f"{hour:02d}:00",
                    'is_explicit': False,
                    'period': period,
                    'range': (start_hour, end_hour)
                }
        
        return None
    
    @staticmethod
    def parse_date(text: str) -> Optional[str]:
        """Parse date from text, returns YYYY-MM-DD"""
        text_lower = text.lower()
        today = datetime.now()
        
        # Explicit date pattern YYYY-MM-DD
        date_match = re.search(r'(\d{4}-\d{2}-\d{2})', text)
        if date_match:
            return date_match.group(1)
        
        # Relative dates
        if 'today' in text_lower:
            return today.strftime('%Y-%m-%d')
        if 'tomorrow' in text_lower:
            return (today + timedelta(days=1)).strftime('%Y-%m-%d')
        if 'day after tomorrow' in text_lower:
            return (today + timedelta(days=2)).strftime('%Y-%m-%d')
        
        # Weekday names
        weekdays = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        for i, day in enumerate(weekdays):
            if day in text_lower:
                days_ahead = (i - today.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7  # Next week if same day
                target_date = today + timedelta(days=days_ahead)
                return target_date.strftime('%Y-%m-%d')
        
        # Default: 7 days from now
        return (today + timedelta(days=7)).strftime('%Y-%m-%d')


def build_smart_parse_prompt(user_text: str) -> str:
    """Enhanced prompt that preserves time information"""
    return (
        "You are an AI assistant that extracts structured task information from natural language.\n"
        "IMPORTANT: If the user mentions a specific time (like '11:00am', 'afternoon', 'morning'), "
        "include it in the description exactly as stated.\n\n"
        "Return ONLY a JSON object with these fields:\n"
        "- description: string (preserve time mentions like 'at 11:00am' or 'in the afternoon')\n"
        "- duration_mins: integer (estimated minutes, default 30-60)\n"
        "- priority: 'Low' | 'Medium' | 'High'\n"
        "- subject: string (e.g., 'Science', 'Personal', 'Work')\n\n"
        f"Input: \"{user_text}\"\n\n"
        "Output only valid JSON:"
    )


def _call_gemini_client(prompt: str, model: str, api_key: str, max_tokens: int = 512, timeout: int = 30) -> str:
    """Call Gemini using available SDK"""
    if genai_legacy is not None:
        try:
            genai_legacy.configure(api_key=api_key)
            model_obj = genai_legacy.GenerativeModel(model)
            resp = model_obj.generate_content(prompt)
            
            if hasattr(resp, 'text') and resp.text:
                return resp.text
            if hasattr(resp, 'candidates') and resp.candidates:
                return str(resp.candidates[0].content)
            return str(resp)
        except Exception as e:
            logger.error(f"Gemini call failed: {e}")
            raise
    
    raise RuntimeError("No Gemini SDK available. Install google-generativeai")


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from model response"""
    if not text:
        return None
    
    # Try to find JSON in response
    start = text.find('{')
    if start != -1:
        for end in range(len(text), start, -1):
            candidate = text[start:end]
            try:
                return json.loads(candidate)
            except:
                continue
    
    # Try code blocks
    match = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", text, re.IGNORECASE)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass
    
    return None


def parse_task_with_smart_scheduling(
    user_text: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> Dict[str, Any]:
    """
    Parse task with automatic time extraction and scheduling
    
    Example inputs:
    - "Study science at 11:00am" -> schedules at 11:00
    - "Call mom in the afternoon" -> schedules at 14:30 (2:30 PM)
    - "Team meeting tomorrow morning" -> schedules tomorrow at 9:00
    """
    
    api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GENAI_API_KEY")
    model = model or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash-exp"
    
    if not api_key:
        raise ValueError("No API key. Set GEMINI_API_KEY environment variable.")
    
    # Step 1: Parse time from user input
    time_info = SmartTimeParser.parse_time(user_text)
    date_info = SmartTimeParser.parse_date(user_text)
    
    # Step 2: Call LLM to extract task details
    prompt = build_smart_parse_prompt(user_text)
    
    try:
        raw_response = _call_gemini_client(prompt, model=model, api_key=api_key)
        parsed_data = _extract_json_from_text(raw_response)
        
        if not parsed_data:
            # Fallback parsing
            parsed_data = {
                "description": user_text,
                "duration_mins": 60,
                "priority": "Medium",
                "subject": "General"
            }
    except Exception as e:
        logger.error(f"LLM parsing failed: {e}")
        parsed_data = {
            "description": user_text,
            "duration_mins": 60,
            "priority": "Medium",
            "subject": "General"
        }
    
    # Step 3: Add scheduling information
    result = {
        **parsed_data,
        "deadline": date_info,
        "scheduled_date": date_info,
        "scheduled_time": None,
        "scheduled_hour": None,
        "scheduled_minute": None,
        "time_parsing": {
            "detected": time_info is not None,
            "raw_input": user_text
        }
    }
    
    if time_info:
        result["scheduled_time"] = time_info['time_str']
        result["scheduled_hour"] = time_info['hour']
        result["scheduled_minute"] = time_info['minute']
        result["time_parsing"]["hour"] = time_info['hour']
        result["time_parsing"]["minute"] = time_info['minute']
        result["time_parsing"]["is_explicit"] = time_info.get('is_explicit', False)
        
        if not time_info.get('is_explicit'):
            result["time_parsing"]["period"] = time_info.get('period')
            result["time_parsing"]["suggested_range"] = time_info.get('range')
    
    return result


def generate_schedule_slots(tasks: List[Dict[str, Any]], date: str = None) -> List[Dict[str, Any]]:
    """
    Generate time slots for tasks that don't have specific times
    Uses RL-like logic to optimize placement
    """
    if date is None:
        date = datetime.now().strftime('%Y-%m-%d')
    
    # Available time slots (8 AM to 10 PM in 30-min increments)
    slots = []
    for hour in range(8, 22):
        for minute in [0, 30]:
            slots.append({'hour': hour, 'minute': minute, 'available': True})
    
    scheduled_tasks = []
    
    for task in tasks:
        if task.get('scheduled_hour') is not None:
            # Task has explicit time
            scheduled_tasks.append({
                **task,
                'start_time': f"{task['scheduled_hour']:02d}:{task['scheduled_minute']:02d}",
                'end_time': f"{(task['scheduled_hour'] + task.get('duration_mins', 60) // 60):02d}:{((task['scheduled_minute'] + task.get('duration_mins', 60)) % 60):02d}"
            })
            
            # Mark slots as unavailable
            duration = task.get('duration_mins', 60)
            start_idx = (task['scheduled_hour'] - 8) * 2 + (task['scheduled_minute'] // 30)
            slots_needed = (duration + 29) // 30
            for i in range(start_idx, min(start_idx + slots_needed, len(slots))):
                if i < len(slots):
                    slots[i]['available'] = False
        else:
            # Find best available slot based on priority
            priority_score = {'High': 3, 'Medium': 2, 'Low': 1}.get(task.get('priority', 'Medium'), 2)
            
            # Prefer morning for high priority
            preferred_start = 0 if priority_score == 3 else len(slots) // 3
            
            for i in range(preferred_start, len(slots)):
                if slots[i]['available']:
                    duration = task.get('duration_mins', 60)
                    slots_needed = (duration + 29) // 30
                    
                    # Check if enough consecutive slots available
                    all_available = all(
                        i + j < len(slots) and slots[i + j]['available'] 
                        for j in range(slots_needed)
                    )
                    
                    if all_available:
                        start_hour = slots[i]['hour']
                        start_minute = slots[i]['minute']
                        end_minute = start_minute + duration
                        end_hour = start_hour + end_minute // 60
                        end_minute = end_minute % 60
                        
                        scheduled_tasks.append({
                            **task,
                            'scheduled_hour': start_hour,
                            'scheduled_minute': start_minute,
                            'scheduled_time': f"{start_hour:02d}:{start_minute:02d}",
                            'start_time': f"{start_hour:02d}:{start_minute:02d}",
                            'end_time': f"{end_hour:02d}:{end_minute:02d}",
                            'auto_scheduled': True
                        })
                        
                        # Mark as unavailable
                        for j in range(slots_needed):
                            if i + j < len(slots):
                                slots[i + j]['available'] = False
                        break
    
    return sorted(scheduled_tasks, key=lambda x: (x.get('scheduled_hour', 24), x.get('scheduled_minute', 0)))


# Example usage
if __name__ == "__main__":
    # Test cases
    test_inputs = [
        "Study science at 11:00am",
        "Call mom in the afternoon",
        "Team meeting tomorrow morning at 9:30",
        "Buy groceries tonight",
        "Finish homework by Friday evening"
    ]
    
    print("=" * 80)
    print("SMART TASK PARSING & SCHEDULING TEST")
    print("=" * 80)
    
    parsed_tasks = []
    for user_input in test_inputs:
        print(f"\n📝 Input: '{user_input}'")
        try:
            result = parse_task_with_smart_scheduling(user_input)
            print(f"✅ Parsed:")
            print(f"   Description: {result['description']}")
            print(f"   Date: {result['scheduled_date']}")
            if result['scheduled_time']:
                print(f"   Time: {result['scheduled_time']} (Hour: {result['scheduled_hour']})")
            else:
                print(f"   Time: Not specified (will auto-schedule)")
            print(f"   Duration: {result['duration_mins']} mins")
            print(f"   Priority: {result['priority']}")
            print(f"   Subject: {result['subject']}")
            
            parsed_tasks.append(result)
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Generate complete schedule
    print("\n" + "=" * 80)
    print("📅 GENERATED SCHEDULE")
    print("=" * 80)
    
    schedule = generate_schedule_slots(parsed_tasks)
    for task in schedule:
        auto = " (auto-scheduled)" if task.get('auto_scheduled') else ""
        print(f"{task['start_time']} - {task['end_time']}: {task['description']}{auto}")