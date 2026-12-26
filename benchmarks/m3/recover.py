"""Retry only non-terminated clips. Never publish their provisional transcript."""

from app.amd.recovery import split_retry


def recovery(worker, log):
    def retry(index, audio, partial):
        def recognize(pieces):
            features = worker.asr_processor.apply_transcription_request(audio=pieces)
            return worker._execute("asr", features)

        replacement = split_retry(audio, recognize)
        log.append(dict(index=index, partial=partial.text, replacement=replacement.text))
        print("recovered", index, len(partial.text), len(replacement.text), flush=True)
        return replacement

    return retry
