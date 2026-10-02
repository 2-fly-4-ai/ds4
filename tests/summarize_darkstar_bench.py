#!/usr/bin/env python3
"""Join saved API responses with final server decode counters, excluding warmup.

Writes a machine-readable summary on stdout. Token totals must match the API;
never use content streaming duration as a proxy for model decode throughput.
"""
import collections
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
runs = json.loads((root / "results.json").read_text())
groups = collections.defaultdict(list)
for row in runs:
    groups[row["arm"], row["repeat"]].append(row)
for (arm, repeat), rows in groups.items():
    path = root / f"{arm}-pass{repeat}.log"
    if not path.exists():
        raise SystemExit("This summarizer requires an interleaved benchmark")
    finished, pending = [], None
    for line in path.read_text().splitlines():
        found = re.search(r"gen=(\d+).*decoding chunk=.*avg=([\d.]+) t/s ([\d.]+)s", line)
        if found:
            pending = {"decode_tokens": int(found[1]), "server_decode_tps": float(found[2]),
                       "decode_seconds": float(found[3])}
        if "ds4-server: chat " in line and "finish=" in line and pending:
            finished.append(pending)
            pending = None
    # The first request has an eight-token cap but may terminate at EOS earlier.
    if not finished or not 0 < finished[0]["decode_tokens"] <= 8 or len(finished) != len(rows) + 1:
        raise SystemExit(f"Incomplete or unexpected request sequence in {path}")
    for row, timing in zip(rows, finished[1:]):
        if timing["decode_tokens"] != row["usage"]["completion_tokens"]:
            raise SystemExit(f"Token accounting mismatch: {row['case']}")
        row.update(timing)

totals = collections.defaultdict(lambda: {"requests": 0, "tokens": 0, "decode_seconds": 0., "wall_seconds": 0.})
by_case = collections.defaultdict(lambda: collections.defaultdict(lambda: {"tokens": 0, "decode_seconds": 0., "wall_seconds": 0.}))
for row in runs:
    total = totals[row["arm"]]
    total["requests"] += 1
    for group in (total, by_case[row["case"]][row["arm"]]):
        group["tokens"] += row["decode_tokens"]
        group["decode_seconds"] += row["decode_seconds"]
        group["wall_seconds"] += row["wall_s"]
for group in list(totals.values()) + [v for c in by_case.values() for v in c.values()]:
    group["decode_tps"] = group["tokens"] / group["decode_seconds"]
print(json.dumps({"runs": runs, "totals": totals, "by_case": by_case}, indent=2))
