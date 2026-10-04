#!/usr/bin/env python3
"""Matched production-auto replay after all selected-stack state gates pass.

This produces evidence, never merge approval. Preserve every repeat and stop
on failure. Reuse archived benchmark tooling without mutating its closed run.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from replay_prefix_integration import GATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("lane", choices=("shared", "miss", "tools"))
    args = parser.parse_args()
    root = args.campaign.resolve()
    scripts = args.archive / "tests"
    for gate in GATES:
        status = json.loads((root / "jobs" / ("selected-" + gate) / "status.json").read_text())
        if status["status"] != "passed":
            raise RuntimeError("Required gate not passed: " + gate)
    cfg = json.loads((root / "manifest.json").read_text())
    profiles = (("qwen27-q8", 250), ("qwen27-q4", 150),
                ("darkstar-qwen27", 150), ("qwen35", 250))
    for profile, lines in profiles:
        job = "selected-main-" + profile + "-" + args.lane
        output = root / "api" / job
        if args.lane == "tools":
            command = [sys.executable, str(scripts / "campaign_tool_turns.py"),
                       str(root), profile, str(output), "--repeats", "2",
                       "--context", "8192", "--background-lines", "150"]
        else:
            command = [sys.executable, str(scripts / "campaign_profile_bench.py"),
                       str(root), profile, str(output), "--", "--binary", "./ds4-server",
                       "--baseline-binary", str(Path(cfg["main_root"]) / "ds4-server"),
                       "--arms", *( ["auto", "baseline"] if args.lane == "miss" else ["baseline", "auto"] ),
                       "--context", "8192", "--tokens", "256", "--repeats", "2",
                       "--interleave", "--vary-seed", "--stream", "--background-lines", str(lines),
                       "--cases", "code", "sampled-code", "sampled-story", "sampled-edit",
                       "sampled-json", "tool-code-sampled"]
            if args.lane == "miss":
                command += ["--force-prefix-miss"]
        subprocess.run([sys.executable, str(scripts / "campaign_run.py"), str(root),
                        job, "--seconds", "2100", "--", *command], check=True)
        for tool in ("campaign_summarize.py", "campaign_compare.py", "campaign_result_tables.py"):
            subprocess.run([sys.executable, str(scripts / tool), str(root)],
                           check=True, stdout=subprocess.DEVNULL)
        comparisons = json.loads((root / "comparisons.json").read_text())
        result = comparisons["comparisons"][job]
        expected = 16 if args.lane == "tools" else 12
        if result["total"]["pairs"] != expected:
            raise RuntimeError("Incomplete comparison: " + job)
        if args.lane == "miss" and any(result["total"][k] != 0 for k in
                ("baseline_cached_tokens", "candidate_cached_tokens")):
            raise RuntimeError("Forced-miss fixture reused tokens: " + job)
        print(json.dumps({"job": job, "comparison": result}), flush=True)


if __name__ == "__main__":
    main()
