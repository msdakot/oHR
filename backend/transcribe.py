from faster_whisper import WhisperModel

_model = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        _model = WhisperModel("base", device="cpu", compute_type="int8")
    return _model


def transcribe_audio(path: str) -> str:
    model = get_model()
    segments, _info = model.transcribe(path, beam_size=5)
    return " ".join(segment.text.strip() for segment in segments).strip()
