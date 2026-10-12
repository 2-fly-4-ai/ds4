# GLM vision cache: user-approved integration with qualification gaps

Integrated on October 12, 2026 (Pacific/Fiji) from candidate `9b3bbb04`, onto
main baseline `7f107e11da08558ec2bf70ba95bb89af80e94435`.
The user explicitly approved merging after being told the reversed-order test
hit the memory guard and original-model full-server regression was unfinished.
This approval does **not** clear the safety latch or authorize a risky rerun.

## Scope

Only the GLM 5.3 server image-embedding cache, its model-free test and build
dependencies are integrated. Cache payload is bounded to 64 MiB / eight entries,
uses exact image bytes and engine identity, returns request-owned copies, and is
serialized by the existing inference mutex. It is cleared with the server.
Original and uncensored GLM use the same cache path; other model families retain
their previous uncached path. Diagnostic cache-disable/audit controls are retained.

No language/vision weights, MTP heads, model-selection defaults, inference kernels,
quantization/calibration code or safety limits changed. No upstream merge, remote
push, service restart or model inference run was performed during integration.
SSD/distributed/CUDA inference internals were not edited; their full runtime
regression has not been certified by this integration.

## Rebuilt integration checks

- `make -j2 all ds4_test test-vision-cache`: passed; Metal production server rebuilt.
- `./ds4_test --server`: passed model-free parser/rendering/cache suite.
- `make ds4_server_cpu.o`: passed CPU-only compilation; production binary remains Metal.
- Cache unit test with ASan and UBSan: passed.
- `git diff --check`: passed.
- Server SHA-256: `0a6390b7e63cf38a8e50abe81551d2f9ad99a6a310bea03c76e79a14f877f5da`.

## Existing evidence and limitations

Candidate evidence is retained on `model/glm53-uncensored-20261006`, commits
`9b3bbb04` and `8a7a07c6`, under `speed-bench/glm-improvements-20261011` and
`speed-bench/glm-cache-live-20261012`.

Both vision towers passed 30 total byte-exact cache-hit checks over five images
each. The uncensored full-server cache-on/off pair each passed 11 transitions;
all nine completed answers and token-usage objects matched. Invalid-image,
cancellation, recovery and cache eviction checks passed. Preliminary repeated
screenshot TTFT was 7.104 seconds disabled versus 3.610 enabled; follow-up was
3.699 versus 0.205 seconds. These are single-pair observations, not certified
reversed-order benchmark results.

The repeat cache-disabled control exceeded 112 GiB for three polls, peaking at
112.358612 GiB. The guard stopped it cleanly with zero swap growth and no GPU
fault. The final run never started. The durable latch remains at
`/Users/brianfarley/Documents/Codex/2026-08-18/let/work/glm53-uncensored/speed-bench/glm-cache-live-20261012/SAFETY_STOP.json`.
Do not clear it or bypass it by opening another campaign automatically.

Full original-model server regression, complete reversed-order qualification,
target-logit/state/RNG oracle and live testing of this rebuilt integration remain
uncompleted. User accepted those integration gaps; they are not claimed passed.
