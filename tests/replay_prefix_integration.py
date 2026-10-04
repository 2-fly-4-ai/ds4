#!/usr/bin/env python3
"""Replay known full-state gates serially against the selected integration build.

The archived job manifests supply unchanged fixtures and original model paths,
not arbitrary commands. Every replay is independently bounded by campaign_run.
No failed gate is retried and no benchmark starts from this correctness driver.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


GATES = (
    "owner-prefix-qwen27-q8-edges",
    "owner-prefix-qwen27-q4",
    "owner-prefix-darkstar",
    "owner-prefix-qwen35",
    "owner-prefix-recapture-q8-production-head",
    "owner-prefix-recapture-q4-production-head",
    "owner-prefix-recapture-darkstar-production-head",
    "owner-prefix-recapture-darkstar-nohead-canonical",
    "owner-prefix-darkstar-canonical-padding",
    "owner-prefix-recapture-moe-greedy-depth1",
    "owner-prefix-recapture-moe-greedy-depth4",
    "owner-prefix-qwen27-q8-16k",
    "owner-prefix-qwen35-16k",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    # Reuse archived fixtures, not their older execution policy. Correctness
    # replays need the same AC/sleep/resource guards as the timing driver.
    runner = Path(__file__).with_name("campaign_run.py")
    archive = args.archive / "speed-bench/campaign-20261004/jobs"
    # Small model-free gates use no GPU/weight load.
    for name in ("snapshot_bytes", "sampling", "qwen_policy"):
        subprocess.run([sys.executable, str(runner), str(args.campaign),
                        "selected-" + name, "--seconds", "60", "--non-model",
                        "--", "./tests/test_" + name], check=True)
    for job in GATES:
        previous = json.loads((archive / job / "status.json").read_text())
        command = previous["command"]
        if previous["status"] != "passed":
            raise RuntimeError("Refusing failed archived gate: " + job)
        if "./tests/test_qwen_owner_prefix" not in command:
            raise RuntimeError("Unexpected archived executable: " + job)
        executable = command.index("./tests/test_qwen_owner_prefix")
        if (len(command) != executable + 2 or
                not command[-1].endswith(".gguf") or
                any(not item.startswith(("OWNER_", "DS4_QWEN_MTP_HEAD="))
                    for item in command[1:executable]) or
                (executable and command[0] != "env")):
            raise RuntimeError("Unexpected archived gate shape: " + job)
        subprocess.run([sys.executable, str(runner), str(args.campaign),
                        "selected-" + job, "--seconds", "900", "--", *command],
                       check=True)
    print("SELECTED_PREFIX_CORRECTNESS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
