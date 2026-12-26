"""Compare paired, warmed M5 measurements from observe.py and profile_cli.py.

Each --pair contains the two server event logs and their CLI traces, in
baseline then candidate order. Use identical input manifests and check content
and upload SHA-256 separately. Injected faults belong to a different cohort.
"""

import argparse
import json
import statistics
from pathlib import Path


def measure(server, client):
    trace = json.loads(client.read_bytes())
    requests = [e for e in trace["events"] if e["name"] == "request"]
    jobs = [e["task"] for e in requests if e["method"] == "POST"]
    if trace["exit"] or not jobs or len(jobs) != len(set(jobs)):
        raise ValueError(f"Failed CLI run, missing or duplicate task in {client}")
    events = [json.loads(line) for line in server.read_bytes().splitlines()]
    files = []
    for task in jobs:
        (file,) = [e for e in events if e["event"] == "file" and e["task"] == task]
        (commit,) = [e for e in events if e["event"] == "commit" and e["task"] == task]
        (response,) = [
            e
            for e in events
            if e["event"] == "get"
            and e.get("task") == task
            and e.get("status") == "completed"
        ]
        batches = [b["stats"] for b in file["batches"]]
        if not commit["ok"] or any(
            b["oom_retries"] or b["generation_retries"] for b in batches
        ):
            raise ValueError(f"Unexpected retry or uncommitted task {task}")
        files.append(
            {
                "task": task,
                "audio_s": file["duration"],
                "words": file["words"],
                "forward": file["forward"],
                "batches": [s[:2] for s in file["stages"]],
                "limits": [[b["asr_limit"], b["align_limit"]] for b in batches],
                "peak_gib": max(b["peak_gib"] for b in batches),
                "worker_s": sum(b["wall_s"] for b in batches),
                "asr_s": sum(s[2] for s in file["stages"] if s[0] == "asr"),
                "align_s": sum(s[2] for s in file["stages"] if s[0] == "align"),
                "decode_merge_s": file["elapsed"],
                "commit_s": commit["seconds"],
                "lookup_s": response["lookup"],
                "http_s": response["seconds"],
                "response_bytes": response["bytes"],
                "peak_rss_kib": response["rss_kib"],
            }
        )
    poll_requests = sum(e["s"] for e in requests if e["method"] == "GET")
    poll = sum(e["s"] for e in trace["events"] if e["name"] == "poll")
    # Exclude the health request. Older traces lack an explicit wait span.
    waits = [e["s"] for e in trace["events"] if e["name"] == "wait"]
    return {
        "files": files,
        "cli_s": trace["elapsed"],
        "cpu_s": trace["cpu"],
        "client_peak": trace["peak"],
        "response_bytes": sum(f["response_bytes"] for f in files),
        "worker_s": sum(f["worker_s"] for f in files),
        "decode_merge_s": sum(f["decode_merge_s"] for f in files),
        "request_s": sum(e["s"] for e in requests),
        "poll_s": poll,
        "wait_s": sum(waits) if waits else None,
        "poll_non_http_s": poll - poll_requests + requests[0]["s"],
        "audio_s": sum(f["audio_s"] for f in files),
    }


def compare(pairs):
    if len(pairs) < 5:
        raise ValueError("At least five warmed pairs are required")
    runs = []
    reference = None
    for baseline, previous, candidate, current in pairs:
        group = [measure(baseline, previous), measure(candidate, current)]
        for run in group:
            signature = [
                [f[k] for k in ("audio_s", "words", "forward", "batches", "limits")]
                for f in run["files"]
            ]
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError(
                    "Input duration, word count, forward count, batch or limit changed"
                )
        runs.append(group)
    summary = {}
    for metric, threshold in [("decode_merge_s", 3), ("cli_s", 5), ("worker_s", None)]:
        medians = [statistics.median(run[i][metric] for run in runs) for i in (0, 1)]
        delta = 100 * (medians[1] / medians[0] - 1)
        summary[metric] = {
            "medians": medians,
            "delta_pct": delta,
            "review": threshold is not None and delta >= threshold,
        }
    return {"summary": summary, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=4,
        type=Path,
        action="append",
        required=True,
        metavar=("OLD_SERVER", "OLD_CLI", "NEW_SERVER", "NEW_CLI"),
    )
    print(json.dumps(compare(parser.parse_args().pair), indent=2))
