#!/usr/bin/env python3
"""Narrow GLM test exception: existing 512-row workspace, 4K test capacity.

Run under campaign_run.py. This does NOT authorize the blocked 4096-row profile
or change production defaults. Refuse launch above 16 GiB ambient non-file RAM.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from campaign_run import active_workers, memory

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("campaign",type=Path)
ap.add_argument("mode",choices=("restore","restore-long","api","controls"))
args=ap.parse_args()
cfg=json.loads((args.campaign/"manifest.json").read_text())
approved=cfg.get("approved_glm_low_workspace")
if approved!={"chunk":512,"context":4096,"initial_nonfile_limit_gib":16}:
    raise SystemExit("Missing exact reviewed configuration")
if active_workers(): raise SystemExit("Model overlap")
mem=memory()
if mem["nonfile_gib"]>16: raise SystemExit("Ambient RAM exceeds reduced-workspace preflight limit")
profile=json.loads((args.campaign/"inventory.json").read_text())["profiles"]["glm53"]
model=profile["model"]
if Path(model).name!="GLM-5.3-Flash-Q2-Q4K-Attention-SharedDownQ4K.gguf":
    raise SystemExit("Unexpected model; new allocation review required")
root=Path(cfg["experiment_root"])
env={k:v for k,v in os.environ.items() if not k.startswith(("DS4_","HOT_","QWEN_"))}
env["DS4_GLM53_PREFILL_CHUNK"]="512"
if args.mode in ("restore","restore-long"):
    if args.mode=="restore-long": env["GLM_RESTORE_LONG"]="1"
    command=[str(root/"tests/test_glm_restore_contract"),model]
else:
    job="glm-low-controls" if args.mode=="controls" else "glm-low-api"
    command=[sys.executable,str(root/"tests/bench_parallel_tools.py"),
        str(args.campaign.resolve()),"glm53",str((args.campaign/"api"/job).resolve()),
        "--repeats","4" if args.mode=="controls" else "2","--context","4096"]
    if args.mode=="controls":
        command+=["--control-only","--control-tokens","256","--warmup-tokens","256"]
print(json.dumps({"reviewed_low_workspace":approved,"initial_memory":mem,
                  "command":command,"production_defaults_changed":False}),flush=True)
os.execve(command[0],command,env)
