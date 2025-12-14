"""
Gemini-compatible LLM wrapper for parsing tasks.
- Supports the new Google GenAI SDK (google-genai / google.genai) and
  the legacy google.generativeai package if available.
- Falls back to an HTTP endpoint only for non-Gemini model ids (keeps you from hitting 404s
  when using Gemini aliases like `gemini-2.0-flash`).

Environment variables:
  GEMINI_API_KEY  - your Gemini API key (used by older code paths)
  GENAI_API_KEY   - API key the new google-genai SDK reads (optional; script will set it)
  GEMINI_MODEL    - your desired model id (e.g., "models/text-bison-001" or "gemini-2.0-flash")

Example:
  parsed = parse_task_with_gemini("Finish ML assignment: classification lab by 2025-11-25 (~90 mins).", api_key="...", model="...")
"""

import os
import json
import re
import logging
from typing import Optional, Dict, Any

import requests

# load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # python-dotenv is optional; continue if not installed
    pass

# Try to import both new and legacy SDKs if available
genai_new = None
genai_legacy = None
try:
    # new Google GenAI SDK (recommended)
    from google import genai as _genai_new  # package: google-genai (importable as google.genai)
    genai_new = _genai_new
except Exception:
    genai_new = None

try:
    # legacy package used in older examples
    import google.generativeai as _genai_legacy  # package: google-generativeai
    genai_legacy = _genai_legacy
except Exception:
    genai_legacy = None

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Try to extract the first JSON object from a model's textual output."""
    if not text:
        return None

    # 1) Try to find the first balanced {...} block by scanning
    start = text.find('{')
    if start != -1:
        for end in range(len(text), start, -1):
            candidate = text[start:end]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    # 2) Look for triple-backtick JSON blocks
    m = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", text, re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    # 3) Inline braces fallback
    m2 = re.search(r"({[\s\S]*})", text)
    if m2:
        try:
            return json.loads(m2.group(1))
        except Exception:
            pass

    return None


def build_parse_prompt(user_text: str) -> str:
    """Prompt asking a model to return only a JSON object with the specified schema."""
    return (
        "You are an assistant that extracts structured task info from a user's natural language.\n"
        "Return a JSON object with fields:\n"
        "- description (string)\n"
        "- duration_mins (integer, estimated in minutes)\n"
        "- priority (Low|Medium|High)\n"
        "- deadline (YYYY-MM-DD if present or null)\n"
        "- subject (string or null)\n\n"
        "Output ONLY the JSON object, nothing else.\n\n"
        f"Input: \"{user_text}\"\n"
    )


def _call_gemini_client(prompt: str, model: str, api_key: str, max_tokens: int = 512, timeout: int = 30) -> str:
    """
    Robust client caller:
      1) Try new google-genai SDK (google.genai)
      2) Try legacy google.generativeai via GenerativeModel (works for your test)
      3) Try other legacy shapes (generate, Client().generate)
    Returns raw text string whenever possible, or str(resp) as last resort.
    """

    new_err = None
    legacy_err = None

    # 1) New google-genai SDK (importable as `from google import genai`)
    if genai_new is not None:
        try:
            if api_key:
                os.environ.setdefault("GENAI_API_KEY", api_key)
            client = genai_new.Client()
            resp = client.models.generate_content(model=model, contents=[{"prompt": prompt}])
            # common extraction attempts:
            if hasattr(resp, "text") and resp.text:
                return resp.text
            # newer object may have result.candidates[].content.parts[0].text
            try:
                cand = resp.result.candidates[0]
                # nested shape
                content = getattr(cand, "content", None)
                if content is not None:
                    parts = getattr(content, "parts", None)
                    if parts and len(parts) > 0:
                        return parts[0].text
                # fallback stringify candidate
                return str(cand)
            except Exception:
                return str(resp)
        except Exception as e:
            new_err = e

    # 2) Legacy google.generativeai via GenerativeModel (your working pattern)
    if genai_legacy is not None:
        try:
            # configure if supported
            try:
                genai_legacy.configure(api_key=api_key)
            except Exception:
                pass

            # Try the GenerativeModel object pattern (what you used successfully)
            try:
                model_obj = getattr(genai_legacy, "GenerativeModel", None)
                if model_obj is not None:
                    m = model_obj(model)
                    # Prefer generate_content if available
                    if hasattr(m, "generate_content"):
                        resp = m.generate_content(prompt)
                    else:
                        # fallback to generate or callable
                        if hasattr(m, "generate"):
                            resp = m.generate(prompt)
                        else:
                            resp = m(prompt)

                    # extract text from response
                    if isinstance(resp, dict):
                        if "candidates" in resp and len(resp["candidates"]) > 0:
                            return resp["candidates"][0].get("content") or resp["candidates"][0].get("output", "")
                        if "content" in resp:
                            return resp["content"]
                        return json.dumps(resp)
                    if hasattr(resp, "text") and resp.text:
                        return resp.text
                    if hasattr(resp, "candidates") and resp.candidates:
                        first = resp.candidates[0]
                        return getattr(first, "content", str(first))
                    return str(resp)
            except Exception:
                # fall through to other legacy shapes
                pass

            # Try top-level generate(...) if present
            try:
                resp = genai_legacy.generate(model=model, prompt=prompt, max_output_tokens=max_tokens)
                if isinstance(resp, dict):
                    if "candidates" in resp and len(resp["candidates"]) > 0:
                        return resp["candidates"][0].get("content") or resp["candidates"][0].get("output", "")
                    if "content" in resp:
                        return resp["content"]
                    return json.dumps(resp)
                return str(resp)
            except Exception:
                # Try Client().generate(...) as last legacy attempt
                try:
                    client = genai_legacy.Client()
                    resp = client.generate(model=model, prompt=prompt, max_output_tokens=max_tokens)
                    if isinstance(resp, dict):
                        if "candidates" in resp and len(resp["candidates"]) > 0:
                            return resp["candidates"][0].get("content") or resp["candidates"][0].get("output", "")
                        if "content" in resp:
                            return resp["content"]
                        return json.dumps(resp)
                    return str(resp)
                except Exception as e:
                    raise e
        except Exception as e:
            legacy_err = e

    # If both failed, raise with helpful diagnostics
    msgs = []
    if new_err:
        msgs.append(f"new_sdk_err={repr(new_err)}")
    if legacy_err:
        msgs.append(f"legacy_err={repr(legacy_err)}")
    if not msgs:
        msgs.append("no compatible client installed (google-genai or google-generativeai)")

    raise RuntimeError("Gemini client call failed: " + " ; ".join(msgs))



def _call_gemini_http(prompt: str, model: str, api_key: str, max_tokens: int = 512, timeout: int = 30) -> str:
    """
    Generic HTTP fallback for older Generative Language API endpoints (NOT Vertex AI).

    NOTE: Gemini model aliases (those that start with "gemini-") are typically
    NOT available at the generativelanguage.googleapis.com endpoint and will 404.
    To prevent confusing 404s, we raise an explicit error for Gemini-style aliases
    and instruct the user to install the new SDK or use a Vertex/GenAI path.
    """
    if model.lower().startswith("gemini-"):
        raise RuntimeError(
            "The HTTP fallback cannot call Gemini model aliases like 'gemini-2.0-flash'. "
            "Install the google-genai SDK (pip install google-genai) or use Vertex AI/official client and set GENAI_API_KEY."
        )

    # Example endpoint — adapt to your environment if needed
    endpoint = f"https://generativelanguage.googleapis.com/v1/models/{model}:generate"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "prompt": prompt,
        "maxOutputTokens": max_tokens
    }

    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()

    try:
        j = resp.json()
        if isinstance(j, dict):
            if "candidates" in j and len(j["candidates"]) > 0:
                return j["candidates"][0].get("content") or json.dumps(j)
            if "outputs" in j and len(j["outputs"]) > 0:
                out0 = j["outputs"][0]
                if isinstance(out0, dict):
                    return out0.get("content") or out0.get("text") or json.dumps(out0)
            return json.dumps(j)
        return str(j)
    except ValueError:
        return resp.text


def parse_task_with_gemini(
    user_text: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 512,
    timeout: int = 30,
    prefer_client: bool = True
) -> Dict[str, Any]:
    """
    Call Gemini (or a generative model) and parse the JSON response (returns dict).
    - If api_key/model not provided, tries GEMINI_API_KEY/GEMINI_MODEL env vars.
    - prefer_client: try installed client libraries first.
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GENAI_API_KEY")
    model = model or os.getenv("GEMINI_MODEL")

    if not api_key:
        raise ValueError("No Gemini API key set. Provide api_key or set GEMINI_API_KEY/GENAI_API_KEY env var.")
    if not model:
        raise ValueError("No Gemini model set. Provide model or set GEMINI_MODEL env var.")

    prompt = build_parse_prompt(user_text)

    # Try client first (if desired)
    raw_text = None
    last_exc = None

    if prefer_client:
        try:
            raw_text = _call_gemini_client(prompt, model=model, api_key=api_key, max_tokens=max_tokens, timeout=timeout)
        except Exception as e:
            last_exc = e
            logger.warning("Gemini client call failed, falling back to HTTP (if applicable): %s", e)

    # If client not used or failed, try HTTP fallback
    if raw_text is None:
        try:
            raw_text = _call_gemini_http(prompt, model=model, api_key=api_key, max_tokens=max_tokens, timeout=timeout)
        except Exception as e:
            logger.exception("HTTP call to Gemini endpoint failed. Check endpoint and credentials.")
            # Surface the original client exception too if present
            if last_exc:
                raise RuntimeError(f"Client error: {last_exc}; HTTP error: {e}") from e
            raise

    # Try to parse JSON out of the model's text
    parsed = _extract_json_from_text(raw_text)
    if parsed is not None:
        return parsed

    # Final fallback: try to load whole text as JSON
    try:
        return json.loads(raw_text)
    except Exception:
        # If still failing, return raw text so the caller can inspect
        return {"raw": raw_text}


# Minimal CLI demo when running file directly
if __name__ == "__main__":
    example = "Finish ML assignment: classification lab and write short report. ~90 mins. Due 2025-11-25."
    try:
        parsed = parse_task_with_gemini(example)
        print("Parsed result:", json.dumps(parsed, indent=2))
    except Exception as e:
        logger.exception("Gemini parse failed: %s", e)
