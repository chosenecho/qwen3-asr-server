"""One parsed ASR result per clip. Split retries may contribute multiple leaves."""

from dataclasses import dataclass

_NAMES = {
    "chinese": "zh",
    "english": "en",
    "cantonese": "yue",
    "arabic": "ar",
    "german": "de",
    "french": "fr",
    "spanish": "es",
    "portuguese": "pt",
    "indonesian": "id",
    "italian": "it",
    "korean": "ko",
    "russian": "ru",
    "thai": "th",
    "vietnamese": "vi",
    "japanese": "ja",
    "turkish": "tr",
    "hindi": "hi",
    "malay": "ms",
    "dutch": "nl",
    "swedish": "sv",
    "danish": "da",
    "finnish": "fi",
    "polish": "pl",
    "czech": "cs",
    "filipino": "fil",
    "persian": "fa",
    "greek": "el",
    "hungarian": "hu",
    "macedonian": "mk",
    "romanian": "ro",
    "mandarin": "zh",
    "cmn": "zh",
}
_NAMES.update({code: code for code in _NAMES.values()})
_NAMES.update(dict.fromkeys(("zh-cn", "zh-tw", "zh-hans", "zh-hant"), "zh"))
_NAMES.update(dict.fromkeys(("en-us", "en-gb", "en-au"), "en"))


def normalize(label):
    if not isinstance(label, str):
        return "unknown"
    value = label.strip().casefold().replace("_", "-")
    return _NAMES.get(value, "unknown")


def aggregate(labels):
    known = {normalize(label) for label in labels} - {"unknown"}
    if len(known) > 1:
        return "mul"
    return next(iter(known), "unknown")


@dataclass(frozen=True)
class Transcript:
    text: str
    languages: tuple[str, ...] = ()

    @classmethod
    def parse(cls, processor, ids):
        parsed = processor.decode(ids, return_format="parsed")
        if isinstance(parsed, dict):
            parsed = [parsed]
        return [
            cls(item["transcription"], (normalize(item.get("language")),))
            for item in parsed
        ]
