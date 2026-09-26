# Darkstar sampled MTP — 2026-09-27

## Change

Previously dense-Qwen nonzero-temperature requests entered the speculation API
but immediately performed plain target decoding. This experiment adds sampled
verification for the audited Darkstar NVFP4/BF16 matrix layout. No weights,
quantization, Metal kernels, model-selection defaults or power settings change.

The existing MTP head supplies deterministic proposals. The verifier reads full
target rows and applies the ordinary temperature/top-k/top-p/min-p sampler. Only
matching proposals are committed; on rejection, the RNG draw is restored, the
recurrent state is rolled back to the committed prefix, and its full target
logits are retained for normal sampling. This preserves the serial sampling
stream when the target rows agree. It does not silently force greedy output.

The shared session implementation serves both CLI and API. Greedy MTP is
unchanged. Sampled auto mode measures two plain tokens and three-round trial
windows. If speculative cost per committed token does not beat plain by 5%, it
backs off for 32/64/128 ordinary tokens before retrying. Explicit
`DS4_QWEN_MTP_K` retains fixed-depth diagnostic behavior (0 disables drafting).
Sampled tool-enabled API requests stay serial, including forced-greedy syntax
segments: tool-driven sampling-policy transitions require token-aware protocol
verification before they can safely use this batch path. The benchmark code
prompts below are ordinary text/code generation, not tool-calling agent turns.

## Correctness and scope

- `state-v1`: short-prompt greedy/rewind/ownership tests plus sampled tokens,
  RNG state and final full logits at temperatures .3/.7/1, depths 1/4/7, varied
  top-k/top-p/min-p and seeds. Passed; final logit error zero.
- `state-v2`: 2,048 actual prompt tokens, five sampled cases including the
  adaptive path. Every committed boundary's entire logits vector was compared
  bit-for-bit with serial decoding. Tokens and RNG state also matched exactly.
  EOS input, one-token budget and one-slot output buffer checks passed.
- `api-final/state-validation.log`: the final capability-gated binary's
  short-prompt state suite also passed, with bit-identical full logits at every
  committed boundary, matching RNG and tokens, and actual sampled draft hits.
- The existing model-free sampling distribution tests and server unit suite
  passed. CPU-only compilation passed; no large CPU inference was performed.
- `qwen27-q8-state` is an intentionally retained FAILED broad-enablement probe:
  the older Q8 batched path failed strict full-logit bit parity. Greedy winner
  parity is insufficient evidence for sampled parity. Consequently capability
  checks require NVFP4 output/FFN and BF16 attention/GDN matrices, with no routed
  experts. Older Q8/Q4 and sparse Qwen keep their prior sampled behavior.
- DeepSeek, GLM, Qwen Flash Next, SSD and distributed dispatch are unchanged.
  This is not a new CUDA/distributed validation claim.

## Measurement protocol

M5 Max 128 GiB, macOS Automatic. One model process at a time, 4K allocation,
short real prompts, seed 42, thinking disabled, 192-token cap (JSON stops at
157). Off disables MTP and prompt lookup; auto uses the model's own sidecar.
Each process gets an excluded warm-up. Report decode from server logs separately
from complete request wall time; API responses do not provide a timings object.
Output hashes, bodies, usage, executable hashes and logs are retained.

`api-v1` is the first implementation without the sampled cost fallback. It
improved sampled coding/JSON but slowed prose; it is not the shipped policy.
`api-v2` tests adaptation, auto then off, two repetitions each. Its paired
hashes all match. Subsequent checks and final comparison are recorded below.

## Final matched API comparison

`api-final` reverses the earlier order: off then auto, one repetition of each
case on the final capability-gated binary. Temperature is .7 for sampled cases.

| Workload | Off decode t/s | Auto decode t/s | Off wall seconds | Auto wall seconds |
|---|---:|---:|---:|---:|
| Sampled coding | 16.24 | 31.82 | 12.672 | 6.838 |
| Sampled JSON | 16.53 | 34.15 | 10.359 | 5.355 |
| Sampled story | 15.87 | 16.09 | 12.902 | 12.615 |
| Greedy coding (regression control) | 15.56 | 32.02 | 13.126 | 6.667 |

All paired output hashes match. Sampled coding is 1.96x decode throughput,
with 46% lower total request time; JSON is 2.07x, with 48% lower request time.
Prose is essentially neutral, not a claimed meaningful speed win.

The earlier auto-first `api-v2` two-run means were coding 16.82 → 33.685 t/s,
JSON 16.805 → 36.415, story 16.91 → 16.79. This supports the direction of the
coding/JSON result across both orders, not a thermal-controlled maximum-speed
claim. Absolute rates varied over sustained testing. `api-v2` predates the
capability guard but uses the same Darkstar sampled/adaptive arithmetic.

`legacy-Q8_0-state-final` and `legacy-Q4_64A-state-final` passed after the
guard: sampled tokens, RNG and every full-logit boundary remain identical to
their serial paths, and sampled draft counts stay zero. Existing greedy MTP,
rewind and ownership tests still pass. These are preservation checks, not new
sampled-MTP speed claims for the older quants.

Swap stayed at 4.25 MiB during the checks. The supervised GLM profile is restored
after every run; no production server settings are replaced by this harness.

## Integration

Retained on main as `ec246b2`, with the sampled-tool protocol guard in `acdc3ff`.
Main CLI/server/eval/bench/agent builds succeeded. Sampling and server unit tests
passed. `main-smoke` used the rebuilt main server for 64 sampled coding tokens;
its 262-character response exactly matches the tested 192-token output prefix.
GLM was restored ready afterward; no model-selection default or weights changed.
No GitHub push was performed during this task.
