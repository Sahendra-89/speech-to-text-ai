import os
import av

# Compatibility fix: Recent PyAV versions (>=14) removed the 'metadata_errors' parameter
# which faster-whisper 1.x passes to av.open().
_orig_av_open = av.open
def _safe_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _orig_av_open(*args, **kwargs)
av.open = _safe_av_open

from faster_whisper import WhisperModel

_model = None

def get_model():
    global _model
    if _model is None:
        model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
        print(f"Loading Faster-Whisper model ({model_size})...")
        _model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"
        )
        print("Whisper model loaded successfully!")
    return _model

def sanitize_language(language):
    if not language:
        return None
    lang = str(language).strip().lower()
    if lang in ("", "auto", "none", "null", "undefined"):
        return None
    return lang

def transcribe_audio(file_path: str, language: str = None):
    model = get_model()
    target_language = sanitize_language(language)

    # First attempt with vad_filter enabled
    segments, info = model.transcribe(
        file_path,
        language=target_language,
        beam_size=5,
        vad_filter=True
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    # Fallback without vad_filter if VAD filtered out quiet speech
    if not text:
        fallback_segments, fallback_info = model.transcribe(
            file_path,
            language=target_language,
            beam_size=5,
            vad_filter=False
        )
        text = " ".join(
            segment.text.strip()
            for segment in fallback_segments
        ).strip()
        if text:
            info = fallback_info

    return {
        "text": text,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4)
    }
