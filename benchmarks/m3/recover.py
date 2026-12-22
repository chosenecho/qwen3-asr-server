"""Retry only non-terminated clips. Never publish their provisional transcript."""

from app.amd.worker import GenerationLimit
from app.audio import _find_low_energy_offset


def recovery(worker, log):
    def retry(index, audio, partial):
        def split(wav, depth):
            if depth > 2 or len(wav) < 16000:
                raise ValueError("Repeated generation limit on short audio")
            radius = min(len(wav) // 6, 16000)
            left = len(wav) // 2 - radius
            cut = left + _find_low_energy_offset(wav[left : left + 2 * radius], 1600)
            pieces = [wav[:cut], wav[cut:]]
            features = worker.asr_processor.apply_transcription_request(audio=pieces)
            try:
                texts = worker._execute("asr", features)
            except GenerationLimit as exc:
                texts, failed = exc.texts, exc.indices
                for i in failed:
                    texts[i] = split(pieces[i], depth + 1)
            return " ".join(x.strip() for x in texts if x.strip())

        replacement = split(audio, 0)
        log.append(dict(index=index, partial=partial, replacement=replacement))
        print("recovered", index, len(partial), len(replacement), flush=True)
        return replacement

    return retry
