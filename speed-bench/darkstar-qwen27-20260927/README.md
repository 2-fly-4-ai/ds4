# Darkstar Qwen3.8 27B — M5 Max integration, 2026-09-27

## Result

Installed a separate NVFP4/BF16 DS4 artifact and its **own** BF16 MTP sidecar.
Preserved source packed weights; did not requantize the MLP or LM head. Existing
models/quants and profile defaults are unchanged. New profile: `darkstar-qwen27`.

Hardware: M5 Max, 128 GiB, macOS Automatic (`powermode 0`). One large model process
at a time. Test worker bound to loopback, no production disk KV cache. Production
GLM service was restored after each experiment. Swap stayed at 4.25 MiB throughout
the recorded runs (no growth). No fan/power settings changed.

## Short-prompt API generation

Matched converted weights, 4K allocated context, seed 42, thinking disabled,
192-token generation cap (JSON stopped naturally at 112). Three greedy cases
and one sampled case. Rates are the server's decode rates, **not** tokens divided
by total request time. No-MTP also disables prompt lookup; auto retains the
existing engine router and the checkpoint's own MTP head.

| Workload | Temperature | Off decode t/s | Auto decode t/s | Off request seconds | Auto request seconds |
|---|---:|---:|---:|---:|---:|
| Python LRU cache + tests | 0 | 19.47 | 37.98 | 10.418 | 5.613 |
| Lighthouse story | 0 | 19.32 | 21.42 | 10.449 | 9.521 |
| Structured JSON | 0 | 19.30 | 39.93 | 6.439 | 3.453 |
| Creative story | 0.7 | 18.65 | 17.97 | 10.858 | 11.291 |

Source: `api-v4/`. Every off/auto response content hash matched, including the
fixed-seed sampled case. These are short-workload measurements, not a promise of
38–40 t/s for all tasks. Sampling showed no speed win. JSON content was valid
after removing the model's Markdown fence, but **failed raw-JSON formatting**.
Code/prose were truncated intentionally at the benchmark cap; they are not
claims of successful full-program execution or broad model-quality evaluation.

## Retained prefill optimization

Previously NVFP4 matrix dispatch for more than eight input rows issued one full
weight pass per row. The candidate reuses the existing eight-row verifier kernel
for full groups and the scalar kernel for tails. No new Metal kernel, packed
layout change or extra requantization is involved.

Same weights, prompts, automatic drafting, seed, 4K allocation and 128-token
output cap in each baseline/candidate pair. Both start with a separate warm-up.
Actual prompt lengths are 2,035 (coding) and 2,029 (story), not merely the allocated
window. Common reference text is synthetic, included in saved request JSON.

| Case/order | Baseline prefill t/s | Candidate prefill t/s | Baseline request seconds | Candidate request seconds |
|---|---:|---:|---:|---:|
| Coding, baseline first | 31.98 | 51.11 | 67.422 | 44.113 |
| Prose, baseline first | 29.60 | 48.27 | 76.943 | 50.888 |
| Coding, candidate first | 31.33 | 59.22 | 69.145 | 38.110 |

Prefill gains: about **60–89%** in these runs; total request time fell **34–45%**.
All corresponding response hashes matched. Sources: `prefill-baseline/`,
`prefill-candidate/`, `prefill-candidate-reverse/`, `prefill-baseline-reverse/`.
Each configuration records the executable SHA256. The compatibility-only
baseline source is commit `fe2e532`; the next commit contains the grouped dispatch.

Do not attribute decode improvements to this prefill-only change. Sustained decode
rates varied between passes; the first long-prompt pair actually had lower decode
rates in the candidate (coding 33.89 → 29.82, prose 15.25 → 14.46 t/s), despite lower
total latency. Runs were not a controlled thermal study. The grouped path leaves
one-row decode arithmetic unchanged; the matrix test additionally checks exact
scalar/grouped output bits with non-dyadic activations.

## Correctness and capacity

- All three source weight shards match their published SHA256 values. All source
  manifest entries except the README match. Source revision pinned in converter.
- Independent artifact audit: all **193** NVFP4 matrices and global scales exactly
  match source bits; all **15** MTP tensors match their source, including norm
  convention adjustments. No original-Qwen MTP sidecar was substituted.
- GPU oracle: BF16 embeddings including repeated/first/last rows, bounds and
  output guards; BF16 matrix dispatch; NVFP4 scales, matrix outputs and fused
  SwiGLU; widths 1–9, 13, 15–17, 31 and 64; bit-exact scalar/grouped parity.
- Existing full-model Qwen state test passed: exact rewind logits, ownership
  handoff, repeated 96-token continuation and MTP-versus-serial output parity.
  MTP drafted 86 tokens and accepted 74 in that test (`api-v4/state-validation.log`).
- Existing server unit suite passed. Three converter unit tests and five
  supervisor/catalog tests passed.
- 131,072-token **allocation** plus a short real generation passed without swap
  growth, with 90.76 GiB planned memory (`context-128k/`). This is not a processed
  128K-prompt throughput/recall test. The new profile uses the same 128K cap as
  existing dense-Qwen 27B profiles. No 256K-fit or 256K-speed claim is made.
- No CUDA/distributed tests were performed; no kernels for those backends changed.
  The new BF16 CPU change only expands individual embedding rows; large CPU
  inference was not run.

## Development runs, not headline evidence

`api-v1` exposed unsupported BF16 embedding dispatch; corrected with the existing
BF16 backend. `api-v2` generated coherent output but its harness rejected fenced
JSON. The harness now records that formatting failure honestly while validating
the contained JSON. `api-v3` was exploratory, with a rebuild during its wall-time
window, so it is excluded from matched timing claims. Use `api-v4` and the explicit
binary-hashed prefill pairs above instead. None of these failures crashed macOS;
the harness restored GLM after each one.

## Using the model

Ported to `main` as `3dff349` (model/BF16 compatibility) and `c6a88d2`
(prefill optimization). Main was rebuilt and its server/catalog/kernel tests
passed. The main-checkout coding smoke reproduced the recorded response hash
(`main-smoke/`); the restored GLM service also answered its smoke request correctly.
No GitHub push was performed by this task.

From the main checkout, with the existing serving worker stopped (one large model
at a time):

```sh
DS4_QWEN_MTP_HEAD="$PWD/gguf/darkstar-qwen27/mtp-Darkstar-Qwen3.8-27B-BF16-DS4.gguf" \
  ./ds4 --metal --ctx 131072 \
  -m gguf/darkstar-qwen27/Darkstar-Qwen3.8-27B-NVFP4-BF16-DS4.gguf
```

The supervisor profile is `darkstar-qwen27` (API model ID `qwen`). Its configuration
has the matching sidecar and unsupported disk KV disabled, just like other dense
Qwen profiles. Restart an already-running supervisor to read the new profile;
this task does not silently replace the currently selected GLM service or edit
the separate Mac mini's Pi GUI catalog. The new model is text-only in this port.

Conversion details: `gguf-tools/DARKSTAR-QWEN27.md`.
