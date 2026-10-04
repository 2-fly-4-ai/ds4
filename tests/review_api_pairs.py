#!/usr/bin/env python3
"""Strict, arm-order-independent review of darkstar_api_bench results."""
import argparse
import json
from pathlib import Path
from campaign_run import write_json

def review(root):
    rows=json.loads((root/"results.json").read_text())
    cfg=json.loads((root/"run-config.json").read_text())
    indexed={}
    for r in rows:
        key=(r["repeat"],r["case"],r["arm"])
        if key in indexed: raise ValueError("duplicate result: "+str(key))
        indexed[key]=r
    expected={(r,c,a) for r in range(cfg["repeats"]) for c in cfg["cases"] for a in ("baseline","auto")}
    if set(indexed)!=expected: raise ValueError("Missing or unexpected result rows")
    pairs=[]
    for repeat,case in sorted({(r["repeat"],r["case"]) for r in rows}):
        b=indexed[(repeat,case,"baseline")]; a=indexed[(repeat,case,"auto")]
        differences=[k for k in ("content_sha256","tool_sha256","tool_count","finish")
                     if b.get(k)!=a.get(k)]
        differences += ["usage."+k for k in ("prompt_tokens","completion_tokens","total_tokens")
                        if b["usage"][k]!=a["usage"][k]]
        hit=a["usage"].get("prompt_tokens_details",{}).get("cached_tokens",0)>b["usage"].get("prompt_tokens_details",{}).get("cached_tokens",0)
        pairs.append(dict(repeat=repeat,case=case,differences=differences,new_cache_hit=hit,
            baseline_s=b["wall_s"],candidate_s=a["wall_s"],
            baseline_ttft_s=b["ttft_s"],candidate_ttft_s=a["ttft_s"]))
    def aggregate(p):
        bs=sum(x["baseline_s"] for x in p); cs=sum(x["candidate_s"] for x in p)
        return dict(pairs=len(p),baseline_s=bs,candidate_s=cs,
                    wall_reduction_pct=100*(1-cs/bs) if bs else None)
    result=dict(pairs=pairs,all=aggregate(pairs),
                hits=aggregate([p for p in pairs if p["new_cache_hit"]]),
                misses=aggregate([p for p in pairs if not p["new_cache_hit"]]),
                per_repeat={str(r):aggregate([p for p in pairs if p["repeat"]==r])
                            for r in sorted({p["repeat"] for p in pairs})},
                parity=all(not p["differences"] for p in pairs),
                note="Wall latency, not a decode-kernel speedup. All repetitions retained.")
    write_json(root/"independent-review.json",result)
    print(json.dumps({"root":str(root),**{k:v for k,v in result.items() if k!="pairs"}},indent=2))
    if not result["parity"]: raise SystemExit("Parity failed")
    return result
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("root",type=Path)
    review(ap.parse_args().root)
