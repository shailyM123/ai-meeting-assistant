"""Local Whisper transcription with automatic Hindi-to-English translation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.audio import get_ffmpeg_location


@dataclass
class TranscriptionResult:
    """Structured result from local Whisper transcription."""

    text: str
    detected_language: str
    translated_to_english: bool
    segments: list[dict[str, Any]]


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    translate_hindi: bool = True,
) -> TranscriptionResult:
    """Transcribe audio locally with Whisper and translate Hindi to English if needed."""
    import whisper

    # Ensure ffmpeg is discoverable before Whisper invokes it
    get_ffmpeg_location()

    model = whisper.load_model(model_size)

    # Detect spoken language from the first 30 seconds
    audio = whisper.load_audio(str(audio_path))
    audio_trimmed = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio_trimmed, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected_lang = max(probs, key=probs.get)

    should_translate = translate_hindi and detected_lang == "hi"
    task = "translate" if should_translate else "transcribe"

    result = model.transcribe(str(audio_path), task=task, fp16=False)
    transcript_text = (result.get("text") or "").strip()

    return TranscriptionResult(
        text=transcript_text,
        detected_language=detected_lang,
        translated_to_english=should_translate,
        segments=result.get("segments") or [],
    )
