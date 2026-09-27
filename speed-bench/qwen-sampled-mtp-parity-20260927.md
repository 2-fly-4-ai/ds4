# Qwen sampled-MTP parity and tool calls — 2026-09-27

The dense Qwen sampled verifier now uses scalar-order Metal rows for Q8_0 and
Q4_64A, preserving the exact full-logit distribution used by serial sampling.
The NVFP4/BF16 Darkstar route remains supported. Tool calls now stop a proposed
batch when the DSML parser changes between sampled payload and greedy syntax.

## Correctness

- Darkstar NVFP4/BF16, Q8_0, and Q4_64A: 48 sampled tokens in each of five
  temperature/top-k/top-p/min-p/depth configurations matched serial tokens,
  RNG state, and every full-logit boundary bit-for-bit. These checks also
  passed after a 2,048-token prompt. Checkpoint/rewind tests passed.
- Darkstar and both older quants: sampled calculator tool calls produced the
  same tool name and arguments with MTP off and auto. The Darkstar `write_file`
  tool call also matched. Tool-call IDs are random and are excluded from the
  payload comparison.
- Server unit tests passed. The all-tests target was not used because the live
  supervised server held the test session lock.

## API wall time (seconds; lower is better)

Same model, seed 42, temperature 0.7, 192-token cap, two repeats per case.
Every off/auto pair has identical content and finish reason. These are small
samples, not a universal throughput guarantee.

| Quant | Task | MTP off | Auto | Result |
| --- | --- | ---: | ---: | --- |
| Q4_64A | Story | 7.833 | 8.715 | 11% slower |
| Q4_64A | Code | 8.123 | 7.621 | 6% faster |
| Q4_64A | JSON | 6.909 | 5.361 | 22% faster |
| Q8_0 | Story | 11.063 | 12.640 | 14% slower |
| Q8_0 | Code | 11.456 | 11.907 | 4% slower |
| Q8_0 | JSON | 9.435 | 8.660 | 8% faster |

The old Darkstar measured result remains most favorable: coding 16.24 to
31.82 t/s, JSON 16.53 to 34.15 t/s, and prose roughly neutral (15.87 to
16.09 t/s). The final Darkstar calculator tool-call A/B took 6.153 s off
versus 5.574 s auto, both with the same 31-token tool payload. Do not infer
that MTP improves every prompt: rejected drafts still cost time, especially
for high-entropy prose. The adaptive router backs off after unprofitable
windows, but it cannot eliminate all trial overhead.

Timing rows and model/route configurations are in `speed-bench/qwen-q4-sampled-api-20260927/`,
`speed-bench/qwen-q8-sampled-api-20260927/`, and
`speed-bench/darkstar-final-tool-api-20260927/`.
