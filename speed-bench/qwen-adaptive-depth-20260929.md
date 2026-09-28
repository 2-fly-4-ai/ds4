# Dense Qwen sampled MTP: measured-depth controller

Baseline: `9958a9e` on this M5 Max 128 GB. Existing weights and quants are
unchanged. This work changes scheduling in the shared session engine, not
Metal kernels, the sampler, or the DeepSeek/GLM/Qwen-Next controllers.

## Installed status

Implemented on local `main` in `58d1894c`; `make -j4 all test-qwen-policy`
passed and rebuilt the CLI, server, agent, bench and eval executables. Nothing
was pushed remotely during this task. Existing unrelated working files were
left alone.

The rebuilt production server passed a final streamed Darkstar code/tool smoke
test (`adaptive-qwen-main-smoke-20260929/`). The GLM profile was restored using
the rebuilt server, reports ready with context 262144, and a live API canary
returned exactly `OK`. No benchmark worker remains running. The new controller
is automatic in the shared API/CLI/agent session path when a supported sampled
dense-Qwen request reaches neural speculation. No new user-facing flag is needed.

## What changed

- Two ordinary tokens calibrate fallback cost. The controller learns full
  round cost and conditional accepted-prefix probabilities for depths
  1/2/4/7. It chooses expected time per committed token, not acceptance alone.
- Ordinary-token calibration refreshes after 64 speculative tokens. Poor
  economics cause 16/32/64/128-token pauses, followed by a cheap depth-one
  probe. Sustained success permits occasional deeper probes, with a cooldown
  so an expensive depth is not retried after every successful short block.
- Only examined proposal positions update acceptance. Output-budget limits,
  EOS truncation and protocol boundaries are not counted as rejected suffixes.
- State is session-local, resets on changed frontier/sampling parameters,
  and never consumes RNG. There is no cross-request workload classifier.
- An explicit `DS4_QWEN_MTP_K` still means fixed-depth diagnostics; `0` turns
  drafting off. Leave it unset for automatic operation. Supply the matching
  MTP head as before; the installed supervisor profiles already do that.

### A separate correctness fix

The old greedy verifier exposed a one-hot winner as the next distribution.
That is sufficient for another greedy token, but wrong when tool syntax ends
and the server resumes sampled payload generation. With a protocol-boundary
callback installed, the verifier now preserves full scalar-equivalent logits.
Unaudited layouts use serial evaluation at these boundaries.

The new regression test fails against the old source with
`greedy tool transition retains FULL distribution` and passes on the candidate.
Ordinary greedy decoding without that callback keeps its optimized winner-only
path. This is not a change to the user's requested temperature.

## Method

Three arms: frozen old-auto server, candidate auto, and candidate with both
MTP and prompt lookup disabled. Same weights, prompt, sampler and seed within
each comparison. Streamed HTTP requests, 192-token cap, temperature 0.7,
thinking disabled, 4096-token allocated context, no cached prompt tokens in
the short-prompt suite. Prompts are 29–73 tokens, or 307 with the tool schema.

Two passes reverse arm order; cases are shuffled identically across arms in
each pass. Q4 uses seed 42 twice; Q8 and Darkstar use 42 and 43. One large model
process at a time, swap-growth guard, original GLM service restored afterward.
Power mode was Automatic. Fan speed was not independently measured.

Numbers below are mean complete API request wall times, including prefill,
sampling, streaming and parsing. They are **not pure decode tok/s**. Tool output
is buffered until validated, so its first tool delta can arrive near completion.
Two repeats are an engineering screen, not a statistically established speed
guarantee. Thermal drift and timing-sensitive routing remain sources of noise.

## Q4_64A and Q8_0 results

Positive reduction means lower latency than the old auto controller.

| Quant | Workload | MTP/lookup off (s) | Old auto (s) | New auto (s) | Latency reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_64A | Code | 8.960 | 7.784 | 6.800 | 12.6% |
| Q4_64A | JSON | 7.257 | 5.155 | 5.242 | -1.7% |
| Q4_64A | Story | 8.928 | 9.103 | 8.385 | 7.9% |
| Q4_64A | Tool call | 5.991 | 5.752 | 5.725 | 0.5% |
| Q8_0 | Code | 11.697 | 9.833 | 7.698 | 21.7% |
| Q8_0 | JSON | 9.879 | 8.076 | 6.241 | 22.7% |
| Q8_0 | Story | 12.039 | 12.230 | 10.301 | 15.8% |
| Q8_0 | Prose → code | 11.838 | 9.684 | 7.723 | 20.3% |
| Q8_0 | Tool call | 4.008 | 3.836 | 3.252 | 15.2% |

Equal-count suite wall time decreased 5.9% for Q4 and 19.3% for Q8. Q4's JSON
and tool differences are small; do not advertise them as established gains.
All corresponding response hashes, tool payloads and finish reasons matched.
JSON outputs were parseable after removing Markdown fences; this does not
mean every model response obeyed the request for raw, unfenced JSON.

Evidence: `adaptive-q4-screen-v2/` and `adaptive-q8-mixed-v2/`.

## Darkstar NVFP4/BF16 follow-up

The revised first-probe choice removed the earlier double-digit average
code/edit regression in this screen. Its incremental gain over the old
controller is small, not another large speed breakthrough.

| Workload | MTP/lookup off (s) | Old auto (s) | New auto (s) | Latency reduction |
| --- | ---: | ---: | ---: | ---: |
| Code | 13.423 | 7.510 | 7.348 | 2.2% |
| Code edit | 14.141 | 8.688 | 8.337 | 4.0% |
| JSON | 11.311 | 5.550 | 5.699 | -2.7% |
| Story | 13.737 | 12.495 | 12.102 | 3.1% |
| Tool call | 9.645 | 8.505 | 8.231 | 3.2% |

These small differences overlap the observed run-to-run variation. The large
Darkstar code/JSON benefit versus **MTP off** already existed; do not attribute
all of it to this controller. Evidence: `adaptive-darkstar-mixed-v3/`.

### Higher-temperature, ~2K API check

Darkstar, temperature 1.0, seed 42, 128 generated tokens, 1,955-token code prompt
and 1,949-token story prompt, no reused prompt tokens. One pass, auto → old auto
→ off; treat these as a correctness/stress check, not a repeated speed estimate.

| Workload | Off decode (t/s) | Old auto decode (t/s) | New auto decode (t/s) | Old/new complete request (s) |
| --- | ---: | ---: | ---: | ---: |
| Code | 12.76 | 26.51 | 26.21 | 46.237 / 43.792 |
| Story | 12.75 | 13.30 | 17.84 | 52.100 / 46.382 |

Decode rates are the server's full 128-token decode average, including decoding
overhead, not just GPU kernel throughput. Code decode was essentially unchanged;
the lower code request time came from prefill variation, **not** a new prefill
optimization. Story decode benefited in this example. Prefill/TTFT still took
roughly 39–43 seconds and dominates these requests. All six outputs and usage
counts matched exactly. Evidence: `adaptive-darkstar-2k-hot-sampling/`.

## Correctness and regression checks

- Q4_64A, Q8_0 and Darkstar: 96-token greedy/ownership/rewind checks, plus
  48 sampled tokens in each of five temperature/top-k/top-p/min-p/depth
  configurations. Full logits match bit-for-bit at every committed boundary;
  tokens and RNG match serial execution, including rejected proposals.
- Sampled EOS, one-token budget, one-slot output buffer and forced protocol
  boundaries pass. The added greedy-to-sampled tool boundary retains the exact
  full distribution. Tests include 2,048-token prefill states.
- The final short-prompt comparison comprises 84 streamed requests across
  three quants and three modes, with exact corresponding response hashes,
  tool payloads and finish reasons, plus the six higher-temperature requests
  above. Token accounting matches too. Rejected experiments are counted separately.
- Pure controller tests cover poor-acceptance backoff, recovery, periodic
  scalar recalibration, truncated proposals, expensive-depth cooldown, and
  the batched-layout startup probe abandoning an unprofitable depth.
- Server units, sampling distribution/RNG tests, metadata/tokenizer checks,
  and the 35B metadata/native-MTP contract pass. The latter two require explicit
  model filenames; initial invocations without those arguments were invalid.
- Supervisor/profile tests pass from the production checkout containing the
  installed weights. The isolated worktree does not contain the `gguf/` model
  tree, so its installation-presence checks fail there by construction.
- Metal CLI/server and test builds pass, as does a `DS4_NO_GPU` syntax check.
  The full giant-model/golden suite was not run; these are targeted checks.

## Rejected experiments and limitations

The first depth controller grew back into depth seven too readily, regressing
code/JSON. It was rejected. Remembering depth-specific cost and slowing
re-exploration fixed that behavior in the Q4/Q8 comparison.

Starting every layout at depth two was also insufficient: Darkstar's v2 screen
improved prose by 10.1% but regressed code/edit latency by about 10–11%.
The follow-up starts NVFP4/BF16's genuinely batched exact verifier at depth four,
while Q8/Q4 scalar-order verifier rows start at two. This only seeds the first
measurement; all subsequent decisions still use the same adaptive controller.

No prefill/kernel/quant changes were made. Existing prompt lookup remains in
the router; these results should not be interpreted as new prompt-lookup gains.
CUDA, distributed inference and SSD streaming were not live-benchmarked in
this change. No universal claim across all workloads or context lengths is made.

## Reproduction

Use the frozen baseline binary before replacing it with a new build:

```sh
make -j4 ds4-server ds4 tests/test_qwen_small_runtime test-qwen-policy
DS4_PROFILE_CONTROL_TOKEN=YOUR_LOCAL_CONTROL_TOKEN \
python3 tests/darkstar_api_bench.py \
  --model /absolute/path/to/target.gguf --mtp /absolute/path/to/matching-head.gguf \
  --baseline-binary /absolute/path/to/frozen-baseline/ds4-server \
  --output speed-bench/UNIQUE_RUN_DIRECTORY \
  --cases sampled-story sampled-code sampled-json sampled-edit tool-code-sampled \
  --arms baseline auto off --repeats 2 --tokens 192 --interleave --stream \
  --vary-seed --validate-state --state-prompt-tokens 2048
```

Do not rebuild a binary while the comparison is running. Each arm's config
records its executable SHA-256, model path, context, command and environment.
Output hashes exclude randomly generated tool-call IDs. Tool calls are inspected,
not executed. The harness restores the supervised service even on failure.
