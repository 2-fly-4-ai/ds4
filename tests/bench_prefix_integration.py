#!/usr/bin/env python3
"""Matched production-auto replay after all selected-stack state gates pass.

This produces evidence, never merge approval. Preserve every repeat and stop
on failure. Reuse archived benchmark tooling without mutating its closed run.
"""
import argparse
import hashlib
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
    parser.add_argument("--profiles", nargs="+", choices=("qwen27-q8", "qwen27-q4", "darkstar-qwen27", "qwen35"))
    parser.add_argument("--gates-from", type=Path,
                        help="Reuse completed state gates only for identical source and artifacts")
    args = parser.parse_args()
    root = args.campaign.resolve()
    scripts = args.archive / "tests"
    gates_root = args.gates_from.resolve() if args.gates_from else root
    evidence = json.loads((gates_root / "manifest.json").read_text())["selected_artifacts"]
    for key, path in (("inference_source_sha256", "ds4.c"), ("cli_sha256", "ds4"),
                      ("server_sha256", "ds4-server"), ("state_test_sha256", "tests/test_qwen_owner_prefix")):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != evidence[key]:
            raise RuntimeError("Changed artifact invalidates reused gates: " + path)
    for gate in GATES:
        status = json.loads((gates_root / "jobs" / ("selected-" + gate) / "status.json").read_text())
        if status["status"] != "passed":
            raise RuntimeError("Required gate not passed: " + gate)
    cfg = json.loads((root / "manifest.json").read_text())
    profiles = (("qwen27-q8", 250), ("qwen27-q4", 150),
                ("darkstar-qwen27", 150), ("qwen35", 250))
    for profile, lines in profiles:
        if args.profiles and profile not in args.profiles:
            continue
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
                # A short greeting does not warm the long-prefill path. The
                # shared screens showed a large first-baseline transient.
                # Use the same representative warmup on BOTH miss arms, while
                # retaining every earlier screen and requiring zero reuse.
                command += ["--force-prefix-miss", "--warmup-background-lines", str(lines)]
        subprocess.run([sys.executable, str(Path(__file__).with_name("campaign_run.py")), str(root),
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
