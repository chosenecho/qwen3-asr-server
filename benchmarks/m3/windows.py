"""Sample-based window ownership and same-recording context for M3 trials."""

SR = 16000


def previous(parts, width):
    if width <= 0:
        raise ValueError("Context width must be positive")
    result = []
    last = None
    for part in parts:
        text = None
        if (
            last is not None
            and part["key"] == last["key"]
            and last["end"] == part["start"]
        ):
            text = last["hyp"].strip()[-width:] or None
        result.append(text)
        last = part
    return result


def window(part, size, pad):
    left = max(0, part["start"] - pad)
    right = min(size, part["end"] + pad)
    if (
        not 0 <= left <= part["start"] < part["end"] <= right <= size
        or right - left > 32 * SR
    ):
        raise ValueError("Invalid extended audio window")
    return left, right


def owned(words, start, end, final):
    """Keep each word in the half-open core containing its midpoint."""
    result = []
    for w in words:
        midpoint = round((w["start_time"] + w["end_time"]) * SR / 2)
        if start <= midpoint < end or (final and midpoint == end):
            result.append(w)
    return result


def word_text(words):
    return "".join(w["text"] for w in words)


def new_repeats(parts, candidates, normalize):
    """Reject only new suffix-prefix matches against the actual first pass."""
    indices = []
    for i, (p, q) in enumerate(zip(parts, candidates, strict=True)):
        if (p["key"], p["start"], p["end"]) != (q["key"], q["start"], q["end"]):
            raise ValueError("Mismatched cuts")
        if (
            not i
            or parts[i - 1]["key"] != p["key"]
            or parts[i - 1]["end"] != p["start"]
        ):
            continue
        a, b, c = (normalize(x["hyp"], True) for x in (parts[i - 1], p, q))
        if any(
            a[-k:] == c[:k] and b[:k] != c[:k]
            for k in range(4, min(len(a), len(c)) + 1)
        ):
            indices.append(i)
    return indices


def backwards(a, b):
    return bool(
        a["key"] == b["key"]
        and a["end"] == b["start"]
        and a["words"]
        and b["words"]
        and a["words"][-1]["start_time"] > b["words"][0]["start_time"]
    )


def fix_rounding(a, b):
    """Clamp only zero-duration tail stamps within one 80 ms alignment step."""
    if not backwards(a, b):
        return 0
    end = a["end"] / SR
    tail = [w for w in a["words"] if w["start_time"] > end]
    if (
        not tail
        or any(
            w["start_time"] != w["end_time"] or w["end_time"] > end + 0.08 for w in tail
        )
        or b["words"][0]["start_time"] < end
    ):
        return 0
    for word in tail:
        word["start_time"] = word["end_time"] = end
    return len(tail)


def touching(a, b):
    if (
        a["key"] != b["key"]
        or a["end"] != b["start"]
        or not (a["words"] and b["words"])
    ):
        return False
    cut = a["end"] / SR
    return (
        max(
            abs(a["words"][-1]["end_time"] - cut),
            abs(b["words"][0]["start_time"] - cut),
        )
        <= 0.08 + 1e-9
    )
