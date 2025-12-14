# AI Study Planner & Smart Task Assistant (Demo)

## Prereqs
- Python 3.10+
- (Optional) GPU + appropriate torch wheel
- Node not required; frontend is static HTML

## Setup
1. Clone the project files to local folder.
2. Create a Python virtualenv:
   python -m venv venv
   source venv/bin/activate   (Windows: venv\Scripts\activate)

3. Install backend requirements:
   pip install -r backend/requirements.txt

4. Place your Firebase service account JSON at:
   backend/firebase_service_account.json
   Also set up Firestore or Realtime DB in your Firebase console.

5. (Optional) Edit `frontend/main.js` and insert your Firebase **web** config.

6. Generate dataset (optional):
   python backend/dataset_generator.py

   Or use the provided `tasks_dataset.csv` in project root.

7. Train classifier locally (or via the backend endpoint):
   python backend/model_training.py
   This will print epoch-wise Train/Val accuracy and save `classifier.pth`.

8. Train RL scheduler toy model (optional):
   python backend/rl_scheduler.py
   This prints episode rewards and saves `rl_scheduler.pth`.

9. Run Flask backend:
   cd backend
   python app.py
   (server runs on port 5001 by default)

10. Open frontend:
   Open `frontend/index.html` in browser.
   Use the login form to sign up / sign in (client uses Firebase auth).
   Use the Parse button to send a natural-language task to your LLM endpoint (you can provide `api_url`/`api_key` on prompt or set them as environment variables on server).

## Notes & Next steps
- The Agentic LLM wrapper (`agentic_ai.py`) is generic. Replace `call_llm` with actual SDK/HTTP calls for Gemini or OpenAI (or use official client libs).
- The RL scheduler here is a toy DQN. For production, create a detailed environment with real time windows, user availability, and richer state representation.
- For privacy/security: never push your Firebase service account or API keys to public repos.
- To integrate Gemini specifically, follow Google Cloud’s Gemini API docs and replace `call_llm` with their direct call.

## Files of interest
- backend/model_training.py  -> trains classifier; prints accuracy
- backend/rl_scheduler.py    -> trains toy RL scheduler; prints episode rewards
- backend/agentic_ai.py     -> wrapper for LLM parsing
- backend/app.py             -> Flask backend endpoints
- frontend/index.html, main.js -> minimal UI using Firebase auth

