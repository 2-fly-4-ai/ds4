#!/usr/bin/env python3
"""Run one campaign job with a global deadline, lock, durable ledger and guards.

The process group belongs solely to this job. Never kill unrelated workers.
A persistent safety latch prevents automatic retry after a resource/GPU failure.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def memory():
    raw = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", raw)[1])
    values = {k: int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", raw, re.M)}
    nonfile = sum(values.get(k, 0) for k in (
        "Anonymous pages", "Pages wired down", "Pages occupied by compressor")) * page / 2**30
    swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used = ([\d.]+)([MG])", swap)
    if not match:
        raise RuntimeError("Cannot parse swap usage")
    return {"swap_mib": float(match[1]) * (1024 if match[2] == "G" else 1),
            "nonfile_gib": nonfile}


def power_state():
    raw = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    charge = re.search(r"(\d+)%", raw)
    if not charge:
        raise RuntimeError("Cannot parse battery charge")
    return {"ac": "Now drawing from 'AC Power'" in raw,
            "charge_percent": int(charge[1])}


def interruption_reason(safety, current, initial, power, gap, pressure, now, deadline):
    # Check interruptions before the deadline: sleep can also cause macOS to
    # page memory out. Neither those timings nor that swap delta is a clean run.
    if gap > safety.get("monitor_gap_limit_seconds", 30):
        return "monitoring gap"
    if safety.get("require_ac_power", True) and not power["ac"]:
        return "AC power disconnected"
    if power["charge_percent"] < safety.get("minimum_battery_percent", 20):
        return "battery below reserve"
    if current["swap_mib"] - initial["swap_mib"] > safety["swap_growth_limit_mib"]:
        return "swap growth"
    if pressure >= safety["pressure_consecutive_polls"]:
        return "sustained memory pressure"
    if now >= deadline:
        return "deadline"
    return None


def active_workers():
    raw = subprocess.check_output(["ps", "-axo", "pid=,rss=,comm="], text=True)
    found = []
    for line in raw.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, rss, command = parts
        name = Path(command).name
        if (name in {"ds4", "ds4-server", "ds4-bench", "ds4-eval", "ds4-agent"} or
            (name.startswith("test_") and int(rss) > 1024 * 1024) or
            (any(x in name.lower() for x in ("mlx", "mtplx", "ollama")) and int(rss) > 1024 * 1024)):
            found.append({"pid": int(pid), "rss_kib": int(rss), "command": command})
    return found


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def gpu_fault_logs(root, job):
    # API harnesses redirect their owned server's stderr into separate files.
    # Inspect this job only, never old failures or unrelated user-server logs.
    paths = [root / "jobs" / job / "stdout.log"]
    paths += sorted((root / "api" / job).glob("*-pass*.log"))
    pattern = r"GPU (?:hang|fault)|command buffer.*(?:failed|error)|MTLCommandBufferError"
    return [str(path.relative_to(root)) for path in paths if path.exists() and
            re.search(pattern, path.read_text(errors="replace"), re.I)]


def terminate_group(proc):
    # Child harnesses must not detach their GPU workers into another session.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    # Also clean any surviving descendants after the harness exits.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign", type=Path)
    ap.add_argument("job")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--non-model", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        ap.error("separate the child command with --")
    split = argv.index("--")
    args = ap.parse_args(argv[:split])
    command = argv[split+1:]
    if not command:
        ap.error("command is required")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.job):
        ap.error("invalid job id")
    root = args.campaign.resolve()
    config = json.loads((root / "manifest.json").read_text())
    if config.get("status", "").startswith("closed"):
        raise SystemExit("Campaign closed; no new job started")
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(root, config, args, command)


def run_locked(root, config, args, command):
    safety = config["safety"]
    now = time.time()
    # Explicit per-job budgets accommodate long miss-only controls plus their
    # symmetric warmups. The campaign deadline and resource limits still win.
    job_seconds = float(config.get("job_seconds", {}).get(args.job, args.seconds))
    if not 0 < job_seconds < float("inf"):
        raise SystemExit("Invalid job time budget")
    deadline = min(now + job_seconds, config["deadline_unix"] - safety["cleanup_reserve_seconds"])
    if deadline <= now:
        raise SystemExit("Global campaign deadline reached; no job started")
    if (root / "SAFETY_STOP.json").exists() and not args.non_model:
        raise SystemExit("Safety latch set; inspect before any further model job")
    if not args.non_model:
        blocked=config.get("blocked_model_arguments",[])
        if any(arg == value or arg.endswith("/"+value) or arg.endswith("="+value)
               for arg in command for value in blocked):
            raise SystemExit("This model configuration is blocked after safety review; do not retry")
    # Wall-clock corrections can move kern.boottime within the same boot.
    # The session UUID is stable across those corrections but not a reboot.
    boot_key = "boot_session_uuid" if config.get("boot_session_uuid") else "boot_identity"
    boot_sysctl = "kern.bootsessionuuid" if boot_key == "boot_session_uuid" else "kern.boottime"
    if config.get(boot_key) and subprocess.check_output(
            ["sysctl", "-n", boot_sysctl], text=True).strip() != config[boot_key]:
        raise SystemExit("Machine rebooted during campaign; do not automatically resume model work")
    head = subprocess.check_output(["git", "-C", config["main_root"], "rev-parse", "HEAD"], text=True).strip()
    if head != config["baseline_commit"]:
        raise SystemExit("Main changed externally; preserve it and re-evaluate campaign")
    if not args.non_model and active_workers():
        raise SystemExit("Existing model worker; refusing overlap: " + json.dumps(active_workers()))
    initial = memory()
    initial_power = power_state() if not args.non_model else None
    if initial_power and safety.get("require_ac_power", True) and not initial_power["ac"]:
        raise SystemExit("AC power required; no model job started")
    if initial_power and initial_power["charge_percent"] < safety.get("minimum_battery_percent", 20):
        raise SystemExit("Battery below reserve; no model job started")
    if initial["nonfile_gib"] > safety["nonfile_memory_limit_gib"]:
        raise SystemExit("Initial memory pressure exceeds campaign limit")
    outdir = root / "jobs" / args.job
    outdir.mkdir(parents=True, exist_ok=False)
    state = {"job": args.job, "command": command, "cwd": os.getcwd(), "started_unix": now,
             "deadline_unix": deadline, "job_seconds": job_seconds,
             "requested_seconds": args.seconds, "initial_memory": initial, "initial_power": initial_power,
             "status": "starting"}
    write_json(outdir / "status.json", state)
    proc = None
    reason = None
    pressure = 0
    peak = dict(initial)
    interrupted = False
    def stop(sig, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (outdir / "stdout.log").open("x") as log, (outdir / "resources.jsonl").open("x") as samples:
        try:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status="running", pid=proc.pid, pgid=proc.pid)
            write_json(outdir / "status.json", state)
            last_poll = time.time()
            while proc.poll() is None:
                try:
                    current = memory()
                    power = power_state() if not args.non_model else {"ac": True, "charge_percent": 100}
                except Exception as exc:
                    reason = "memory monitor failed: " + str(exc)
                    break
                poll_time = time.time()
                gap = poll_time - last_poll
                last_poll = poll_time
                samples.write(json.dumps({"time": poll_time, **current, "power": power,
                                          "poll_gap_seconds": gap}) + "\n")
                samples.flush()
                peak = {k: max(peak[k], current[k]) for k in peak}
                pressure = pressure + 1 if current["nonfile_gib"] > safety["nonfile_memory_limit_gib"] else 0
                if interrupted:
                    reason = "interrupted"
                else:
                    reason = interruption_reason(safety, current, initial, power, gap,
                                                 pressure, poll_time, deadline)
                if reason:
                    break
                time.sleep(safety["poll_seconds"])
        except Exception as exc:
            reason = "runner exception: " + str(exc)
        finally:
            if proc is not None:
                terminate_group(proc)
            log.flush()
            fault_logs = gpu_fault_logs(root, args.job)
            gpu_fault = bool(fault_logs)
            if gpu_fault:
                reason = "GPU fault in job log"
            state.update(status="passed" if proc and proc.returncode == 0 and not reason else "failed",
                         exit_code=proc.returncode if proc else None, reason=reason,
                         ended_unix=time.time(), peak_memory=peak, gpu_fault_logs=fault_logs)
            write_json(outdir / "status.json", state)
            with (root / "ledger.jsonl").open("a") as ledger:
                ledger.write(json.dumps(state) + "\n")
    # A nonzero correctness test may safely be investigated. Hangs, resource
    # failures and GPU command faults require an explicit safety investigation.
    if not args.non_model and (reason in {"deadline", "swap growth", "sustained memory pressure",
                                           "monitoring gap", "AC power disconnected", "battery below reserve"} or
                              (reason or "").startswith(("memory monitor failed", "runner exception")) or gpu_fault):
        write_json(root / "SAFETY_STOP.json", {"job": args.job, "reason": reason, "gpu_fault": gpu_fault})
    print(json.dumps(state), flush=True)
    return 0 if state["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
