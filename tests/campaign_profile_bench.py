#!/usr/bin/env python3
"""Use frozen production model/head/CLI options with the existing API workload.

Run under campaign_run.py, never detached. A smaller benchmark context capacity
does not change the production capacity. Disk-cache fixtures are intentionally
excluded here so they cannot contaminate resident-prefix timings.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("campaign",type=Path)
ap.add_argument("profile")
ap.add_argument("output",type=Path)
argv=sys.argv[1:]; split=argv.index("--") if "--" in argv else len(argv)
args=ap.parse_args(argv[:split]); extra=argv[split+1:]
inventory=json.loads((args.campaign/"inventory.json").read_text())
p=inventory["profiles"][args.profile]
if args.profile=="deepseek-v41": raise SystemExit("V4.1 excluded from overnight model experiments")
command=[sys.executable,str(Path(__file__).with_name("darkstar_api_bench.py")),
         "--model",p["model"],"--model-id",p["model_id"],
         "--output",str(args.output),"--standalone"]
if p["mtp_head"]: command += ["--mtp",p["mtp_head"]]
for arg in p["extra"]: command += ["--server-arg="+arg]
command += extra
print(json.dumps({"profile":args.profile,"production_context_capacity":p["context"],
                  "benchmark_command":command,"disk_cache":"disabled for resident-prefix isolation"}),flush=True)
os.execv(sys.executable,command)
