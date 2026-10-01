#!/usr/bin/env python3
"""Run one bounded local experiment, saving output and stopping on swap growth.

This does not start/stop any other service. Ensure no other model is loaded.
Usage: run_guarded_experiment.py LOG SECONDS COMMAND [ARGS...]
"""
import os
import re
import signal
import subprocess
import sys
import time

def swap_mb():
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    return float(re.search(r"used = ([0-9.]+)M", out)[1])

log, limit, *command = sys.argv[1:]
if not command:
    raise SystemExit(__doc__)
initial = swap_mb()
with open(log, "x") as out:
    out.write(f"GUARD command={command!r} initial_swap_mb={initial}\n")
    out.flush()
    proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    start = time.monotonic()
    reason = None
    try:
        while proc.poll() is None:
            if time.monotonic() - start > float(limit):
                reason = "deadline"
            elif swap_mb() - initial > 1024:
                reason = "swap growth above 1 GiB"
            if reason:
                break
            time.sleep(2)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    out.write(f"GUARD exit={proc.returncode} reason={reason} seconds={time.monotonic()-start:.3f} final_swap_mb={swap_mb()}\n")
print(f"{log}: exit={proc.returncode}, guard={reason}")
raise SystemExit(proc.returncode or (1 if reason else 0))
