"""Recover unfinished generations before alignment, using the M3 split policy."""

from app.audio import SAMPLE_RATE, _find_low_energy_offset

from .language import Transcript


class GenerationLimit(ValueError):
    def __init__(self, indices, texts):
        super().__init__("ASR generation limit reached. Split the clip.")
        self.indices = indices
        self.texts = texts


def split_retry(audio, recognize, depth=0):
    """Only replace exhausted parts. Never return an unfinished draft."""
    if depth > 2 or len(audio) < SAMPLE_RATE:
        raise ValueError("Repeated generation limit on short audio")
    radius = min(len(audio) // 6, SAMPLE_RATE)
    left = len(audio) // 2 - radius
    cut = left + _find_low_energy_offset(audio[left : left + 2 * radius], 1600)
    pieces = [audio[:cut], audio[cut:]]
    try:
        texts = recognize(pieces)
    except GenerationLimit as exc:
        texts, failed = exc.texts, exc.indices
        for i in failed:
            texts[i] = split_retry(pieces[i], recognize, depth + 1)
    if len(texts) != 2:
        raise ValueError("Incomplete ASR generation retry")
    # The legacy string-only retry callback has no label evidence.
    plain = all(isinstance(t, str) for t in texts)
    parts = [Transcript(t) if isinstance(t, str) else t for t in texts]
    accepted = [t for t in parts if t.text.strip()]
    if not accepted:
        raise ValueError("Incomplete ASR generation retry")
    text = " ".join(t.text.strip() for t in accepted)
    return (
        text
        if plain
        else Transcript(text, tuple(lang for t in accepted for lang in t.languages))
    )
