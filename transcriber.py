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

LANGUAGE_PROMPTS = {
    "hi": "नमस्ते, यह हिंदी में प्रतिलेखन है।",
    "bn": "নমস্কার, এটি বাংলা অনুলিপি।",
    "mr": "नमस्कार, हे मराठीत प्रतिलेखन आहे.",
    "gu": "નમસ્તે, આ ગુજરાતી ટ્રાન્સક્રિપ્શન છે.",
    "ta": "வணக்கம், இது தமிழ் டிரான்ஸ்கிரிப்ஷன்.",
    "te": "నమస్కారం, ఇది తెలుగు లిప్యంతరీకరణ.",
    "kn": "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ ಲಿಪ್ಯಂತರ.",
    "ml": "നമസ്കാരം, ഇത് മലയാളം ട്രാൻസ്ക്രിപ്ഷൻ ആണ്.",
    "pa": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ, ਇਹ ਪੰਜਾਬੀ ਵਿੱਚ ਪ੍ਰਤੀਲਿਪੀ ਹੈ।",
    "ur": "ہیلو، یہ اردو ٹرانسکرپشن ہے۔",
    "es": "Hola, esta es una transcripción en español.",
    "fr": "Bonjour, ceci est une transcription en français.",
    "de": "Hallo, dies ist eine Transkription auf Deutsch.",
    "it": "Ciao, questa è una trascrizione in italiano.",
    "pt": "Olá, esta es uma transcrição em português.",
    "ru": "Здравствуйте, это транскрипция на русском языке.",
    "ar": "مرحبا، هذا نسخ صوتي باللغة العربية.",
    "ja": "こんにちは、これは日本語の文字起こしです。",
    "ko": "안녕하세요, 이것은 한국어 전사입니다.",
    "zh": "你好，这是中文语音转录。",
    "tr": "Merhaba, bu Türkçe transkripsiyondur.",
    "nl": "Hallo, dit is een transcriptie in het Nederlands.",
}

def transcribe_audio(file_path: str, language: str = None):
    model = get_model()
    target_language = sanitize_language(language)
    prompt = LANGUAGE_PROMPTS.get(target_language) if target_language else None

    # First attempt with vad_filter enabled
    segments, info = model.transcribe(
        file_path,
        language=target_language,
        task="transcribe",
        initial_prompt=prompt,
        beam_size=1,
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
            task="transcribe",
            initial_prompt=prompt,
            beam_size=1,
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
