"""Optional local audio features. No audio is sent to Gemini."""
import json
import os
from pathlib import Path


def transcribe_local(audio_bytes, language):
    """Use an already-downloaded faster-whisper model on CPU."""
    import io

    path = os.environ.get("MEDIVISION_WHISPER_MODEL", "").strip()
    if not path or not Path(path).is_dir():
        raise RuntimeError("Local speech model is not configured")
    from faster_whisper import WhisperModel

    model = WhisperModel(path, device="cpu", compute_type="int8", local_files_only=True)
    segments, _ = model.transcribe(io.BytesIO(audio_bytes), language=language)
    return " ".join(segment.text.strip() for segment in segments).strip()


def speech_html(text, language):
    """Browser speech using a local voice only."""
    payload = json.dumps({"text": text, "lang": {"en": "en-IN", "hi": "hi-IN", "te": "te-IN"}[language]})
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return """<button id="speak" style="padding:8px 14px;border-radius:8px;cursor:pointer">Read aloud</button>
    <span id="status" style="font:13px sans-serif"></span>
    <script>
    const data = """ + payload + """;
    document.getElementById('speak').onclick = () => {
      const status = document.getElementById('status');
      if (!('speechSynthesis' in window)) { status.textContent = ' Speech unavailable'; return; }
      const voices = speechSynthesis.getVoices();
      const voice = voices.find(v => v.localService && v.lang.toLowerCase().startsWith(data.lang.slice(0,2)));
      if (!voice) { status.textContent = ' No local voice available'; return; }
      speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(data.text);
      utterance.voice = voice; utterance.lang = data.lang;
      utterance.onerror = () => { status.textContent = ' Speech unavailable'; };
      speechSynthesis.speak(utterance);
    };
    </script>"""
