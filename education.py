"""Text-only Gemini medical education chat. Uploaded images never enter this module."""
import logging
import os

LANGUAGES = {"en": "English", "hi": "Hindi", "te": "Telugu"}
DEFAULT_MODEL = "gemini-3.5-flash-lite"
CONTEXT_MESSAGES = 12

logger = logging.getLogger("medivision.chat")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("MediVision chat: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.WARNING)
logger.propagate = False

INSTRUCTIONS = """You are MediVision AI, a general medical education assistant.
Explain medical concepts in clear, accessible language. Acknowledge uncertainty.
Provide general education only. Never give definitive diagnoses, interpret images,
prescribe medication or dosages, or make personalized treatment decisions.
For personal symptoms or treatment questions, recommend a qualified healthcare
professional. If a possible medical emergency is described, urge immediate
professional medical assistance or contact with local emergency services.
Do not delay emergency care with questions. Keep answers concise.
"""


class MissingAPIKey(Exception):
    """The Gemini API key is not configured."""


class ChatUnavailable(Exception):
    """The request failed or returned no usable text."""


def has_api_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _log_failure(category: str, status=None) -> None:
    # Log fixed categories and numeric statuses only, never raw SDK errors.
    safe_status = status if isinstance(status, int) and 100 <= status <= 599 else "-"
    logger.warning("category=%s http_status=%s", category, safe_status)


def answer_question(question: str, language: str, history=(), *, response_schema=None) -> str:
    """Send text-only conversation turns to the Gemini Developer API."""
    if language not in LANGUAGES:
        raise ValueError("Unsupported language")
    if not has_api_key():
        _log_failure("missing_environment_variable")
        raise MissingAPIKey()

    try:
        from google import genai
        from google.genai import errors, types
        import httpx
    except ImportError:
        _log_failure("sdk_unavailable")
        raise ChatUnavailable() from None

    # Construct fresh text parts. No upload, file URI or image is accepted.
    contents = [
        {"role": "user" if role == "user" else "model", "parts": [{"text": content}]}
        for role, content in list(history)[-CONTEXT_MESSAGES:]
        if role in {"user", "assistant"} and isinstance(content, str)
    ]
    contents.append({"role": "user", "parts": [{"text": question}]})
    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    try:
        # Explicitly use the configured Gemini key and Developer API.
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip(), vertexai=False)
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**{
                    "system_instruction": INSTRUCTIONS + f"\nRespond in {LANGUAGES[language]}.",
                    "max_output_tokens": 1024,
                    **({"response_mime_type": "application/json", "response_schema": response_schema}
                       if response_schema else {}),
                }),
            )
        finally:
            client.close()
        text = response.text
        if not text or not text.strip():
            _log_failure("empty_or_blocked_response")
            raise ChatUnavailable()
        return text.strip()
    except errors.APIError as error:
        status = getattr(error, "code", None)
        category = "rate_or_quota_limit" if status == 429 else "api_error"
        _log_failure(category, status)
        raise ChatUnavailable() from None
    except (httpx.HTTPError, OSError, ValueError):
        _log_failure("connection_or_configuration_error")
        raise ChatUnavailable() from None


def explain_findings(result, language):
    """Use Gemini to choose an explanation focus, then render grounded text locally."""
    import json

    findings = [
        {"label": str(item["label"]), "score": float(item["score"])}
        for item in result.get("findings", [])
    ]
    if not findings:
        raise ValueError("No findings to explain")
    schema = {
        "type": "OBJECT",
        "properties": {"focus": {"type": "STRING", "enum": ["label", "score", "task"]}},
        "required": ["focus"],
    }
    prompt = (
        "Choose the educational focus for explaining an experimental image model "
        f"output. The model task is {result['task']}. Choose label, score, or task. "
        "Return only the JSON object."
    )
    raw = answer_question(prompt, language, response_schema=schema)
    try:
        focus = json.loads(raw)["focus"]
        if focus not in {"label", "score", "task"}:
            raise ValueError()
    except (ValueError, KeyError, TypeError):
        raise ChatUnavailable() from None
    return focus
