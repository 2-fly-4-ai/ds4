#!/usr/bin/env python3
"""Convert Darkstar ModelOpt weights for DS4's existing NVFP4 layout.

This is a DS4-specific GGUF, NOT a stock llama.cpp NVFP4 file. DS4 consumes
adjacent low/high nibbles, whereas current llama.cpp packs two 8-value halves.
It also reads `.nvfp4_gs`, not `.scale`. Preserve weight/scale bits rather than
requantizing them. FP8 projections are dequantized by the reference converter
to BF16; activation/KV arithmetic follows DS4, not NVIDIA FP8 execution.

The dependency stays unmodified. Its Qwen transforms, tokenizer and MTP export
are reused; only the base NVFP4 writer is replaced inside this process.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def pack_adjacent(weight, scales):
    """Pack four adjacent-nibble groups, then four E4M3 scale bytes (DS4)."""
    if weight.dtype != np.uint8 or scales.dtype != np.uint8:
        raise ValueError("Expected byte views of packed weights and E4M3 scales")
    if weight.ndim != 2 or scales.ndim != 2 or weight.shape[0] != scales.shape[0]:
        raise ValueError("Expected row-major weight and block-scale matrices")
    rows, blocks = scales.shape
    if blocks == 0 or blocks % 4 or weight.shape[1] != blocks * 8:
        raise ValueError("Expected 16-value groups and 64-value superblocks")
    if np.any(scales & 128) or np.any(scales == 127) or np.any(scales == 0):
        raise ValueError("NVFP4 scales must be positive, finite and nonzero")
    return np.concatenate((weight.reshape(rows, -1, 32),
                           scales.reshape(rows, -1, 4)), axis=-1).reshape(rows, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--mtp", action="store_true")
    args = parser.parse_args()
    config = json.loads((args.src / "config.json").read_text())
    text = config.get("text_config", {})
    if (config.get("model_type"), text.get("num_hidden_layers"), text.get("hidden_size")) != ("qwen3_5", 64, 5120):
        raise ValueError("This converter is restricted to the inspected dense Qwen 27B architecture")
    if config.get("quantization_config", {}).get("quant_method") != "modelopt":
        raise ValueError("Expected the inspected ModelOpt source")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".gguf.incomplete")
    if temporary.exists():
        raise FileExistsError(temporary)
    sys.path[:0] = [str(args.llama_cpp), str(args.llama_cpp / "gguf-py")]
    import torch
    import gguf
    from conversion.base import ModelBase

    def repack(self, name, weight, scale, scale2, input_scale):
        if weight.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
            raise ValueError(f"Unexpected NVFP4 storage for {name}: {weight.dtype}, {scale.dtype}")
        gs = scale2.float().reshape(-1)
        if gs.numel() != 1 or not torch.isfinite(gs).all() or not (gs > 0).all():
            raise ValueError(f"Invalid global scale for {name}")
        raw = pack_adjacent(weight.cpu().numpy(), scale.cpu().view(torch.uint8).numpy())
        mapped = self.map_tensor_name(name)
        self.gguf_writer.add_tensor(mapped, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
        # Do not use the upstream helper's "approximately one" elision: DS4
        # needs the exact F32 global multiplier, even when close to identity.
        self.gguf_writer.add_tensor(mapped.removesuffix(".weight") + ".nvfp4_gs", gs.cpu().numpy())
        # DS4 has floating-point activations. Do not label source FP8 input/KV
        # calibration scales as if they were used by this execution backend.

    original_metadata = ModelBase.prepare_metadata

    def metadata(self, *a, **kw):
        original_metadata(self, *a, **kw)
        self.gguf_writer.add_string("ds4.nvfp4.layout", "qs32-scales4-adjacent-global-scale-v1")
        self.gguf_writer.add_string("ds4.source.revision", "186010c64baacbec84203f07bc5c53f765c01e6b")

    ModelBase._repack_nvfp4 = repack
    ModelBase.prepare_metadata = metadata
    sys.argv = [str(args.llama_cpp / "convert_hf_to_gguf.py"), str(args.src),
                "--outfile", str(temporary), "--outtype", "bf16", "--use-temp-file"]
    sys.argv += ["--mtp", "--mtp-shared-embd"] if args.mtp else ["--no-nextn"]
    torch.set_num_threads(4)
    runpy.run_path(sys.argv[0], run_name="__main__")
    temporary.rename(args.out)


if __name__ == "__main__":
    main()
