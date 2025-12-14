# test_ai_studio.py
import os
from dotenv import load_dotenv
load_dotenv()
import google.generativeai as genai

key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY missing in .env")

# configure client
genai.configure(api_key=key)

# Use GenerativeModel object (safe for this package version)
model_name = os.getenv("GEMINI_MODEL") or "models/text-bison-001"
model = genai.GenerativeModel(model_name)

# generate (some versions use generate_content or generate_text)
try:
    # try .generate_content first if available
    resp = model.generate_content("Say hello in one sentence.")
    # `resp` may be an object or dict; try to show useful fields:
    print("RESP (generate_content) repr:", repr(resp))
    print("Maybe text:", getattr(resp, "text", None))
except AttributeError:
    # fallback to older method name
    resp = model.generate("Say hello in one sentence.")
    print("RESP (generate) repr:", repr(resp))
