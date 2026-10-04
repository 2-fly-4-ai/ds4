#!/usr/bin/env python3
"""Bounded Darkstar API comparison; pauses/restores the supervised model.

Run on the Mac with DS4_PROFILE_CONTROL_TOKEN in the environment. All response
text and timings are saved. Off/auto use the SAME weights and sampler. This is
a compatibility/speed check, not a claim of quality parity to unmodified Qwen.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import random
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from api_bench_workloads import reference_background

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--mtp", type=Path, help="Optional external dense-Qwen MTP head")
parser.add_argument("--model-id", default="qwen")
parser.add_argument("--server-arg", action="append", default=[])
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--context", type=int, default=4096)
parser.add_argument("--tokens", type=int, default=192)
parser.add_argument("--repeats", type=int, default=2)
parser.add_argument("--binary", type=Path, default=ROOT / "ds4-server")
parser.add_argument("--baseline-binary", type=Path)
parser.add_argument("--standalone", action="store_true", help="No supervised service is running; leave it stopped")
parser.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VALUE", help="Diagnostic override on the auto arm only")
parser.add_argument("--baseline-env", action="append", default=[], metavar="KEY=VALUE", help="Diagnostic override on the baseline arm only")
parser.add_argument("--interleave", action="store_true", help="Reverse arm order on alternate passes")
parser.add_argument("--stream", action="store_true", help="Measure SSE time to first content/tool token")
parser.add_argument("--vary-seed", action="store_true", help="Use seed 42 + repeat, matched across arms")
parser.add_argument("--temperature", type=float, help="Override the temperature of sampled cases")
parser.add_argument("--background-lines", type=int, default=0)
parser.add_argument("--force-prefix-miss", action="store_true",
                    help="Negative control: unique early reference id per request, matched across arms")
parser.add_argument("--warmup-background-lines", type=int, default=0,
                    help="Untimed representative prefill before each arm")
parser.add_argument("--warmup-tokens", type=int, default=8,
                    help="Untimed generation cap; use 256 for sustained decode controls")
parser.add_argument("--validate-state", action="store_true")
parser.add_argument("--state-only", action="store_true", help="Run correctness before timing experiments")
parser.add_argument("--state-prompt-tokens", type=int, default=0)
parser.add_argument("--state-binary", type=Path, default=ROOT / "tests/test_qwen_small_runtime")
parser.add_argument("--boundary-only", action="store_true")
parser.add_argument("--cases", nargs="+", default=["code", "story", "json", "sampled-story"])
parser.add_argument("--arms", nargs="+", choices=["off", "baseline", "auto"], default=["off", "auto"])
args = parser.parse_args()
if args.warmup_tokens <= 0:
    parser.error("--warmup-tokens must be positive")
if args.force_prefix_miss and args.background_lines <= 0:
    parser.error("--force-prefix-miss requires positive --background-lines")
if args.state_only and not args.validate_state:
    parser.error("--state-only requires --validate-state")
if "baseline" in args.arms and (not args.baseline_binary or not args.baseline_binary.is_file()):
    parser.error("baseline arm requires --baseline-binary")
for p in (args.model, args.mtp, args.binary):
    if p is not None and not p.is_file():
        raise SystemExit(f"Missing {p}")
args.output.mkdir(parents=True, exist_ok=False)
token = os.environ.get("DS4_PROFILE_CONTROL_TOKEN")
if not args.standalone and not token:
    parser.error("supervised mode requires DS4_PROFILE_CONTROL_TOKEN")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(url, body=None, auth=None, timeout=240):
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = "Bearer " + auth
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=headers)
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def control(path, body=None):
    return http("http://100.109.208.12:8001" + path, body, token, 300)


def completion(base, body):
    if not args.stream:
        return http(base + "/v1/chat/completions", body), None
    body = dict(body, stream=True, stream_options={"include_usage": True})
    request = urllib.request.Request(base + "/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    started = time.monotonic()
    first = None
    content, calls, usage, finish = [], {}, None, None
    with opener.open(request, timeout=240) as response:
        for raw in response:
            if not raw.startswith(b"data: "): continue
            payload = raw[6:].strip()
            if payload == b"[DONE]": break
            event = json.loads(payload)
            if "error" in event: raise RuntimeError(event["error"])
            if event.get("usage"): usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                parts = delta.get("tool_calls") or []
                if first is None and (text or parts): first = time.monotonic() - started
                content.append(text)
                for part in parts:
                    call = calls.setdefault(part["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
                    if part.get("id"): call["id"] = part["id"]
                    for key in ("name", "arguments"):
                        call["function"][key] += part.get("function", {}).get(key) or ""
                if choice.get("finish_reason"): finish = choice["finish_reason"]
    return {"choices": [{"message": {"content": "".join(content),
             "tool_calls": [calls[i] for i in sorted(calls)]}, "finish_reason": finish}],
            "usage": usage}, first


def save(name, value):
    (args.output / name).write_text(json.dumps(value, indent=2) + "\n")


save("run-config.json", {k: str(v) if isinstance(v, Path) else v
                         for k, v in vars(args).items()})


def swap_mb():
    raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(re.search(r"used = ([\d.]+)M", raw)[1])


child = None
log = None
guard_stop = threading.Event()
errors = []
initial_swap = swap_mb()


def guard():
    deadline = time.monotonic() + 1800
    while not guard_stop.wait(2):
        if swap_mb() > initial_swap + 1024 or time.monotonic() > deadline:
            errors.append("Swap or 30-minute wall-time guard triggered")
            if child and child.poll() is None:
                child.terminate()
            return


def stop():
    global child, log
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=10)
            errors.append("Worker needed forced termination")
    child = None
    if log:
        log.close()
        log = None


def start(arm, tag):
    global child, log
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "HOT_", "QWEN_"))}
    env["DS4_QWEN_MTP_PROFILE"] = "1"
    if args.mtp: env["DS4_QWEN_MTP_HEAD"] = str(args.mtp)
    if arm in ("auto", "baseline"):
        for assignment in (args.candidate_env if arm == "auto" else args.baseline_env):
            key, value = assignment.split("=", 1)
            if not key.startswith("DS4_"): raise ValueError("Only DS4_ diagnostic overrides are accepted")
            env[key] = value
    if arm == "off":
        env.update(DS4_QWEN_MTP_K="0", DS4_PROMPT_LOOKUP_DISABLE="1")
    binary = args.baseline_binary if arm == "baseline" else args.binary
    command = [str(binary.resolve()), "--metal", "-m", str(args.model),
               "--ctx", str(args.context), "--host", "127.0.0.1", "--port", str(port)]
    command += args.server_arg
    save(tag + "-config.json", {"command": command,
         "cwd": str(binary.resolve().parent),
         "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
         "env": {k: v for k, v in env.items() if k.startswith("DS4_")}})
    log = (args.output / (tag + ".log")).open("x")
    child = subprocess.Popen(command, cwd=binary.resolve().parent, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 180
    while child.poll() is None:
        try:
            http(base + "/v1/models", timeout=1)
            return base
        except OSError:
            if time.monotonic() > deadline:
                break
            time.sleep(.2)
    raise RuntimeError("Worker startup failed; inspect log")


def interrupted(sig, frame):
    raise KeyboardInterrupt()


if args.standalone:
    if subprocess.run(["pgrep", "-x", "ds4-server"], capture_output=True).returncode == 0:
        raise SystemExit("Existing ds4-server; standalone experiment refuses to overlap it")
    status = {"ready": False, "standalone": True}
else:
    status = control("/status")
    if not status.get("ready") or not status.get("pid"):
        raise SystemExit("Original service not ready")
    worker = status["pid"]
    supervisor = int(subprocess.check_output(["ps", "-p", str(worker), "-o", "ppid="], text=True))
    parent_command = subprocess.check_output(["ps", "-p", str(supervisor), "-o", "command="], text=True)
    if "ds4_model_supervisor.py" not in parent_command:
        raise SystemExit("Unexpected worker parent")
save("original.json", status)
for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, interrupted)
watcher = threading.Thread(target=guard, daemon=True)
paused = False
rows = []
try:
    if not args.standalone:
        os.kill(supervisor, signal.SIGSTOP)
        paused = True
        os.kill(worker, signal.SIGTERM)
        for _ in range(200):
            state = subprocess.run(["ps", "-p", str(worker), "-o", "stat="], capture_output=True, text=True).stdout.strip()
            if not state or state.startswith("Z"):
                break
            time.sleep(.1)
        else:
            raise RuntimeError("Original worker still alive; no experiment started")
    watcher.start()
    cases = [
        ("code", "Write a Python LRU cache class using OrderedDict with get and put, plus three unit tests. Return only code.", 0),
        ("story", "Write a vivid short story about a lighthouse keeper receiving a letter from the future.", 0),
        ("json", 'Return only JSON with five objects in an array. Each object has integer id, a planet name, and boolean habitable.', 0),
        ("sampled-story", "Write a vivid short story about a botanist finding an impossible seed in winter.", .7),
        ("sampled-code", "Write a Python LRU cache class using OrderedDict with get and put, plus three unit tests. Return only code.", .7),
        ("sampled-json", 'Return only JSON with five objects in an array. Each object has integer id, a planet name, and boolean habitable.', .7),
        ("sampled-transition", "In one short sentence explain what an LRU cache does. Then write a Python LRU cache using OrderedDict with get and put methods. Finish with two short usage examples.", .7),
        ("sampled-edit", "Revise this Python function to reject negative amounts and use Decimal. Return the revised function and three pytest tests.\n\ndef total_price(items, tax_rate):\n    subtotal = sum(item['price'] * item['quantity'] for item in items)\n    return subtotal * (1 + tax_rate)\n", .7),
        ("tool-sampled", "Call the calculator tool with expression 123 * 47. Do not calculate it yourself or answer in text.", .7),
        ("tool-code-sampled", "Call write_file with path /tmp/hello.py and content exactly two lines: print('hello') followed by print('world'). Do not answer in text.", .7),
    ]
    if not set(args.cases) <= {c[0] for c in cases}:
        raise ValueError("Unknown case")
    cases = [c for c in cases if c[0] in args.cases]
    runs = [(arm, range(args.repeats), arm) for arm in args.arms]
    if args.interleave:
        runs = [(arm, [repeat], f"{arm}-pass{repeat}") for repeat in range(args.repeats)
                for arm in (args.arms if repeat % 2 == 0 else list(reversed(args.arms)))]
    for arm, repeats, tag in ([] if args.state_only else runs):
        base = start(arm, tag)
        # Untimed warm-up, excluded from reported generation comparisons.
        warmup_task = "Say hello." if args.warmup_tokens == 8 else "Write a detailed technical essay about testing databases and recovering from interrupted transactions."
        warmup_prompt = reference_background(args.warmup_background_lines) + warmup_task
        http(base + "/v1/chat/completions", {"model": args.model_id, "messages": [{"role": "user", "content": warmup_prompt}],
             "temperature": 0, "thinking": {"type": "disabled"}, "max_tokens": args.warmup_tokens})
        for repeat in repeats:
            ordered = list(cases)
            if args.interleave: random.Random(42 + repeat).shuffle(ordered)
            for label, prompt, temperature in ordered:
                if errors:
                    raise RuntimeError(errors)
                background = reference_background(args.background_lines,
                    f"{repeat}-{label}" if args.force_prefix_miss else None)
                if temperature > 0 and args.temperature is not None:
                    temperature = args.temperature
                body = {"model": args.model_id, "messages": [{"role": "user", "content": background + prompt}],
                        "temperature": temperature, "seed": 42 + (repeat if args.vary_seed else 0), "max_tokens": args.tokens,
                        "thinking": {"type": "disabled"}, "stream": args.stream}
                if args.stream: body["stream_options"] = {"include_usage": True}
                if label == "tool-sampled":
                    body["tools"] = [{"type": "function", "function": {"name": "calculator",
                        "description": "Evaluate an arithmetic expression exactly.",
                        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                       "required": ["expression"]}}}]
                    body["tool_choice"] = "auto"
                if label == "tool-code-sampled":
                    body["tools"] = [{"type": "function", "function": {"name": "write_file",
                        "description": "Write UTF-8 content to the specified file path.",
                        "parameters": {"type": "object", "properties": {
                            "path": {"type": "string"}, "content": {"type": "string"}},
                            "required": ["path", "content"]}}}]
                    body["tool_choice"] = "auto"
                name = f"{arm}-{repeat}-{label}"
                save(name + "-request.json", body)
                t0 = time.monotonic()
                result, ttft = completion(base, body)
                wall = time.monotonic() - t0
                save(name + "-response.json", result)
                if "error" in result:
                    raise RuntimeError(result["error"])
                msg = result["choices"][0]["message"]
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls") or []
                tool_payloads = [{"name": call["function"]["name"],
                                  "arguments": call["function"]["arguments"]}
                                 for call in tool_calls]
                row = {"arm": arm, "repeat": repeat, "case": label, "wall_s": wall, "ttft_s": ttft,
                       "usage": result.get("usage"), "timings": result.get("timings"),
                       "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                       "tool_sha256": hashlib.sha256(json.dumps(tool_payloads, sort_keys=True).encode()).hexdigest(),
                       "tool_count": len(tool_calls),
                       "finish": result["choices"][0]["finish_reason"], "text_chars": len(content)}
                if not content.strip() and not tool_calls:
                    raise RuntimeError("Empty output")
                if row["finish"] in (None, "error"):
                    raise RuntimeError(f"Incomplete/error response: {row['finish']}")
                if label.startswith("tool-") and (len(tool_calls) != 1 or row["finish"] != "tool_calls"):
                    raise RuntimeError("Expected one complete tool call")
                if label.startswith("tool-"):
                    function = tool_calls[0]["function"]
                    arguments = json.loads(function["arguments"])
                    expected = "calculator" if label == "tool-sampled" else "write_file"
                    required = ("expression",) if expected == "calculator" else ("path", "content")
                    if function["name"] != expected or any(not isinstance(arguments.get(k), str) for k in required):
                        raise RuntimeError("Invalid tool name/argument schema")
                if label in ("json", "sampled-json"):
                    # Record strict-format compliance separately from content
                    # validity; a fenced JSON answer is not a raw-JSON pass.
                    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
                    row["raw_json"] = stripped == content.strip()
                    parsed = json.loads(stripped)
                    if len(parsed) != 5 or any(not isinstance(x.get("id"), int) for x in parsed):
                        raise RuntimeError("JSON validation failed")
                rows.append(row)
                save("results.json", rows)
                print(json.dumps(row), flush=True)
        stop()
    if not args.state_only and len(args.arms) > 1:
        by_key = {(row["arm"], row["repeat"], row["case"]): row for row in rows}
        parity = []
        reference_arm = "off" if "off" in args.arms else args.arms[0]
        for repeat in range(args.repeats):
            for label, _, _ in cases:
                reference = by_key[(reference_arm, repeat, label)]
                for arm in args.arms:
                    if arm == reference_arm: continue
                    other = by_key[(arm, repeat, label)]
                    differences = [key for key in ("content_sha256", "tool_sha256", "tool_count", "finish")
                                   if reference[key] != other[key]]
                    differences += ["usage." + key for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                    if (reference.get("usage") or {}).get(key) !=
                                       (other.get("usage") or {}).get(key)]
                    parity.append({"arm": arm, "reference": reference_arm,
                                   "repeat": repeat, "case": label, "differences": differences})
                    save("parity.json", parity)
                    if differences:
                        message = f"{arm} {label} repeat {repeat} diverged from {reference_arm}: {differences}"
                        # Reversing two-arm order must not turn a failed
                        # equivalence gate into a successful benchmark.
                        if arm != "baseline" or reference_arm != "off": raise RuntimeError(message)
                        print("BASELINE_PARITY_FAILURE:", message, flush=True)
    if args.validate_state:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "HOT_", "QWEN_"))}
        if args.mtp: env["DS4_QWEN_MTP_HEAD"] = str(args.mtp)
        if os.getenv("QWEN_LAYER_DIAG"):
            env["QWEN_LAYER_DIAG"] = "1"
        if os.getenv("QWEN_LAYER_DIAG_ROWS"):
            env["QWEN_LAYER_DIAG_ROWS"] = os.environ["QWEN_LAYER_DIAG_ROWS"]
        if args.state_prompt_tokens:
            env["QWEN_TEST_CONTEXT"] = str(args.state_prompt_tokens)
        if args.boundary_only:
            env["QWEN_BOUNDARY_ONLY"] = "1"
        log = (args.output / "state-validation.log").open("x")
        child = subprocess.Popen([str(args.state_binary.resolve()), str(args.model)],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if child.wait(timeout=300) != 0:
            raise RuntimeError("State/rewind/MTP validation failed")
        stop()
finally:
    try:
        stop()
    finally:
        guard_stop.set()
        if watcher.is_alive():
            watcher.join(timeout=5)
        if paused:
            os.kill(supervisor, signal.SIGCONT)
            restored = control("/switch", {"profile": status["profile"]})
            save("restored.json", restored)
            print("Restored:", json.dumps(restored), flush=True)
            if not restored.get("ready"):
                raise RuntimeError("Original service did not recover")
if errors:
    raise RuntimeError(errors)
