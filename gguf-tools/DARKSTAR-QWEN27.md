# Darkstar Qwen3.8 27B on DS4 / Apple Metal

Source: [HangGlidersRule's mixed ModelOpt checkpoint](https://huggingface.co/HangGlidersRule/Darkstar-Qwen3.8-27B-Abliterated-ModelOpt-W4A16-NVFP4-Mixed-FP8),
revision `186010c64baacbec84203f07bc5c53f765c01e6b`.

This is a separate, abliterated fine-tune. It does **not** replace the installed
Qwen 27B, Qwen Next, GLM or DeepSeek weights. Abliteration changes model behavior;
successful loading and numerical tests do not establish general quality parity
with original Qwen.

## Representation

- Preserve all 193 NVFP4 matrices' E2M1 nibbles, E4M3 block scales and F32 global
  multipliers. No additional low-bit quantization.
- DS4 blocks contain 32 adjacent-nibble bytes **followed by** four scale bytes.
  Stock llama.cpp's layout/nibble order and `.scale` naming are different.
  These files are DS4-specific; do not feed them to a stock GGUF runner.
- Expand the source's FP8 attention/GDN projections to BF16 for existing Metal
  kernels. Keep embeddings and the model's own 15-tensor MTP head in BF16.
- Source FP8 activation/KV calibration metadata is not an instruction to use
  NVIDIA kernels. DS4 uses its existing activation/cache arithmetic. Therefore
  this is not a promise of identical logits to ModelOpt/vLLM execution.
- The converted text model is about 27.4 GB; the matching MTP sidecar is about
  0.86 GB including tokenizer metadata. The original ~22 GB download is retained.
- This initial integration is text-only. The source vision weights remain in
  the download, but this does not install a vision projector.

## Conversion

`darkstar_qwen27_convert.py` wraps, without editing, the local llama.cpp Python
converter. The inspected dependency was the Unsloth bundle at source commit
`58670d128f031e77f7eec680efe08a7af7b9771e`; check the installed
`UNSLOTH_PREBUILT_INFO.json` before reproducing with a different version.

```sh
python gguf-tools/darkstar_qwen27_convert.py --src SOURCE_DIRECTORY \
  --out gguf/darkstar-qwen27/Darkstar-Qwen3.8-27B-NVFP4-BF16-DS4.gguf \
  --llama-cpp LLAMA_CPP_DIRECTORY
python gguf-tools/darkstar_qwen27_convert.py --src SOURCE_DIRECTORY \
  --out gguf/darkstar-qwen27/mtp-Darkstar-Qwen3.8-27B-BF16-DS4.gguf \
  --llama-cpp LLAMA_CPP_DIRECTORY --mtp
```

Use Python with PyTorch, NumPy, safetensors, transformers and the converter's
dependencies. Conversion streams tensors through temporary storage and refuses
to overwrite outputs. Preserve the source LICENSE and provenance files.

All three downloaded weight shards match the source manifest. Its README hash
does not match the current README; all other listed files match. No weight or
configuration checksum mismatch was accepted.

## Validation and benchmarking

```sh
python gguf-tools/tests/test_darkstar_convert.py
python gguf-tools/tests/audit_darkstar_artifact.py --src SOURCE_DIRECTORY \
  --model MODEL_GGUF --mtp MTP_GGUF --llama-cpp LLAMA_CPP_DIRECTORY
cc -O2 -I. tests/test_darkstar_nvfp4.c ds4_metal.o ds4_image.o \
  -o /tmp/test_darkstar_nvfp4 -framework Foundation -framework Metal -lm -pthread
/tmp/test_darkstar_nvfp4
```

The artifact audit independently checks every NVFP4 matrix and all MTP tensors.
The small GPU oracle covers BF16 embedding bounds, BF16 matrix dispatch, NVFP4
matrix arithmetic, per-tensor scaling, fused SwiGLU and scalar/grouped parity.
It does not load a large model or exercise the large CPU inference path.

`tests/darkstar_api_bench.py` is a local supervisor-aware harness. It temporarily
stops the serving model, runs one test worker at a time, and restores the original
profile in `finally`. It records binary hashes, settings, responses and wall time;
server logs supply separate prefill/decode rates. It aborts on >1 GiB swap growth.
Do not concurrently rebuild/replace a binary under comparison. `--validate-state`
also runs the existing Qwen rewind, multi-session ownership and MTP/serial test.

The off arm disables MTP and prompt lookup. The auto arm supplies this model's
own MTP head and retains the engine's existing lookup/drafting policy. Temperature
zero is for deterministic comparisons, not a universal user-facing requirement.
Sampled prose is tested separately. Fenced JSON is recorded as failing raw-JSON
formatting even when the JSON inside is valid.

## Sampled MTP

The audited dense-Qwen NVFP4/BF16 layout now uses its matching NextN/MTP head at nonzero temperature
as well as greedy decoding. Deterministic MTP proposals are checked against draws
from the full target logits with the requested temperature, top-k, top-p and
min-p. A mismatch restores recurrent state and leaves the rejected draw's RNG
position untouched for the caller. No greedy tokens are substituted for samples.
This lives in the shared session engine used by both API and CLI.
Sampled API tool calls use token-aware protocol boundaries: a proposed block
stops before the parser changes between greedy syntax and sampled payload.
Greedy syntax must retain the full next-token distribution at that boundary,
not just its winning token. Audited dense Q8_0 and Q4_64A layouts also support
sampled MTP through scalar-order verifier rows. Unaudited layouts retain the
serial sampled path; greedy-winner parity alone is not sufficient.

By default, sampled decoding measures two plain tokens, then learns the cost
and accepted prefix lengths of depths 1, 2, 4 and 7. It chooses expected wall
time per committed token, including proposal, verification and rollback. It
starts NVFP4/BF16's batched verifier at depth four and Q8/Q4's scalar-order
verifier at two; these are initial measurements, not permanently fixed depths. It
refreshes the plain-token estimate periodically, pauses unprofitable drafting
for 16/32/64/128 tokens, and probes again cheaply so a prose-to-code transition
can recover. Learning is session-local and resets on a changed frontier or
sampler. This limits, but cannot eliminate, trial overhead on unpredictable prose.
An explicit `DS4_QWEN_MTP_K` overrides adaptation for fixed-depth experiments;
`0` disables drafting. Ordinary temperature-zero decoding keeps its existing
policy; tool-boundary handling additionally preserves the full distribution.

See `speed-bench/darkstar-sampled-mtp-20260927/README.md` for measured results and
the scope of parity checks. This is not a claim of speedup for every sampled task.
The adaptive-depth follow-up, including modest Darkstar changes versus stronger
Q8 gains and the tool-boundary regression fix, is documented in
[`speed-bench/qwen-adaptive-depth-20260929.md`](../speed-bench/qwen-adaptive-depth-20260929.md).

## Scope of runtime changes

1. Accept BF16 embeddings in the dense-Qwen row reader and GPU gather, reusing
   the existing GLM BF16 gather rather than inventing another kernel.
2. Route BF16 matrices from the general dispatch to the existing BF16 backend.
3. Serve NVFP4 prefill in groups of eight with existing verifier
   kernels rather than reverting to one full weight pass per input token.

Other quantized tensor types retain their prior dispatch. No CUDA, SSD-streaming,
distributed-inference or production power-mode setting is changed.

Full-model measurements and deployment status are recorded in
`speed-bench/darkstar-qwen27-20260927/README.md`.
