#!/usr/bin/env python3
"""Convert a Hugging Face DFlash2 safetensors drafter checkpoint to DS4 GGUF."""

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

from qwen4_pack import GGMLQuantizer, bf16_to_f32, default_quantizer_library
from qwen4_pack_to_qwen4exp import kv_bytes, w_str


def load_safetensors(path: Path):
    with path.open("rb") as f:
        hlen, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    data_off = 8 + hlen
    return header, data_off


def read_bf16(path: Path, data_off: int, entry: dict) -> np.ndarray:
    s, e = entry["data_offsets"]
    shape = tuple(entry["shape"])
    if entry["dtype"] == "BF16":
        raw = np.fromfile(path, dtype="<u2", count=(e - s) // 2, offset=data_off + s)
        return raw.reshape(shape)
    if entry["dtype"] == "F32":
        raw = np.fromfile(path, dtype="<f4", count=(e - s) // 4, offset=data_off + s)
        return raw.reshape(shape)
    raise ValueError(f"Unsupported dtype: {entry['dtype']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="dir with config.json + model.safetensors")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--library", type=Path, default=default_quantizer_library())
    ap.add_argument("--quant", choices=("q8_0", "f16", "bf16"), default="q8_0")
    args = ap.parse_args()

    cfg = json.loads((args.source / "config.json").read_text())
    dc = cfg["dflash_config"]
    st_path = args.source / "model.safetensors"
    header, data_off = load_safetensors(st_path)
    quantizer = GGMLQuantizer(args.library)

    name_map = {
        "hidden_norm.weight": ("enc.output_norm.weight", "F32"),
        "fc.weight": ("fc.weight", args.quant.upper()),
        "norm.weight": ("output_norm.weight", "F32"),
        "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", args.quant.upper()),
        "candidate_selector.predecessor_codebook": ("selector_predecessor.weight", "Q4_K"),
        "candidate_selector.successor_codebook": ("selector_successor.weight", "Q4_K"),
    }
    n_layer = int(cfg["num_hidden_layers"])
    for il in range(n_layer):
        p = f"layers.{il}"
        name_map[f"{p}.input_layernorm.weight"] = (f"blk.{il}.attn_norm.weight", "F32")
        name_map[f"{p}.self_attn.q_proj.weight"] = (f"blk.{il}.attn_q.weight", args.quant.upper())
        name_map[f"{p}.self_attn.k_proj.weight"] = (f"blk.{il}.attn_k.weight", args.quant.upper())
        name_map[f"{p}.self_attn.v_proj.weight"] = (f"blk.{il}.attn_v.weight", args.quant.upper())
        name_map[f"{p}.self_attn.o_proj.weight"] = (f"blk.{il}.attn_output.weight", args.quant.upper())
        name_map[f"{p}.self_attn.q_norm.weight"] = (f"blk.{il}.attn_q_norm.weight", "F32")
        name_map[f"{p}.self_attn.k_norm.weight"] = (f"blk.{il}.attn_k_norm.weight", "F32")
        name_map[f"{p}.attention_conv.base_kernel"] = (f"blk.{il}.attn_conv_base", "F32")
        name_map[f"{p}.attention_conv.kernel_projection.weight"] = (f"blk.{il}.attn_conv_proj.weight", args.quant.upper())
        name_map[f"{p}.post_attention_layernorm.weight"] = (f"blk.{il}.ffn_norm.weight", "F32")
        name_map[f"{p}.mlp.gate_proj.weight"] = (f"blk.{il}.ffn_gate.weight", args.quant.upper())
        name_map[f"{p}.mlp.up_proj.weight"] = (f"blk.{il}.ffn_up.weight", args.quant.upper())
        name_map[f"{p}.mlp.down_proj.weight"] = (f"blk.{il}.ffn_down.weight", args.quant.upper())
        name_map[f"{p}.mlp_conv.base_kernel"] = (f"blk.{il}.ffn_conv_base", "F32")
        name_map[f"{p}.mlp_conv.kernel_projection.weight"] = (f"blk.{il}.ffn_conv_proj.weight", args.quant.upper())

    TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "Q4_K": 12, "BF16": 30}
    target_layers = [int(x) for x in dc["target_layer_ids"]]
    from qwen4_pack_to_qwen4exp import Arr

    metadata = {
        "general.architecture": (8, "dflash"),
        "general.name": (8, "Qwen4-35B-A3B DFlash2"),
        "general.alignment": (4, 32),
        "dflash.block_count": (4, n_layer),
        "dflash.embedding_length": (4, int(cfg["hidden_size"])),
        "dflash.feed_forward_length": (4, int(cfg["intermediate_size"])),
        "dflash.attention.head_count": (4, int(cfg["num_attention_heads"])),
        "dflash.attention.head_count_kv": (4, int(cfg["num_key_value_heads"])),
        "dflash.attention.key_length": (4, int(cfg["head_dim"])),
        "dflash.block_size": (4, int(dc["block_size"])),
        "dflash.conv_kernel_size": (4, int(dc["conv_kernel_size"])),
        "dflash.conv_group_size": (4, int(dc["conv_group_size"])),
        "dflash.selector_rank": (4, int(dc["selector_rank"])),
        "dflash.selector_top_k": (4, int(dc["selector_top_k"])),
        "dflash.attention.sliding_window": (4, int(cfg.get("sliding_window", 2048))),
        "dflash.target_layers": (9, Arr(4, target_layers)),
        "tokenizer.ggml.mask_token_id": (4, int(dc["mask_token_id"])),
    }

    encoded = []
    for src_name, (dst_name, kind) in name_map.items():
        if src_name not in header:
            raise ValueError(f"Missing tensor in safetensors: {src_name}")
        entry = header[src_name]
        arr = read_bf16(st_path, data_off, entry)
        gguf_dims = list(reversed(entry["shape"]))
        if kind == "F32":
            f32 = bf16_to_f32(arr) if entry["dtype"] == "BF16" else arr.astype(np.float32)
            payload = np.ascontiguousarray(f32, dtype="<f4").tobytes()
        elif kind == "BF16":
            payload = np.ascontiguousarray(arr, dtype="<u2").tobytes()
        elif kind == "F16":
            f32 = bf16_to_f32(arr) if entry["dtype"] == "BF16" else arr.astype(np.float32)
            payload = np.ascontiguousarray(f32, dtype="<f2").tobytes()
        elif kind in ("Q8_0", "Q4_K"):
            mat = arr if entry["dtype"] == "BF16" else (arr.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            payload = quantizer.encode(mat.reshape(-1, mat.shape[-1]), kind)
        else:
            raise ValueError(kind)
        encoded.append((dst_name, TYPE_ID[kind], gguf_dims, payload))

    align = 32
    def al(n):
        return (n + align - 1) // align * align

    prefix = b"GGUF" + struct.pack("<IQQ", 3, len(encoded), len(metadata))
    prefix += b"".join(kv_bytes(k, t, v) for k, (t, v) in metadata.items())
    t_info = bytearray()
    off = 0
    offsets = []
    for name, tid, dims, payload in encoded:
        offsets.append(off)
        t_info += w_str(name) + struct.pack("<I", len(dims))
        t_info += struct.pack("<" + "Q" * len(dims), *dims)
        t_info += struct.pack("<IQ", tid, off)
        off = al(off + len(payload))
    hdr = prefix + t_info
    data_start = al(len(hdr))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as f:
        f.write(hdr)
        f.write(b"\x00" * (data_start - len(hdr)))
        for (_, _, _, payload), pos in zip(encoded, offsets):
            cur = f.tell() - data_start
            if cur < pos:
                f.write(b"\x00" * (pos - cur))
            f.write(payload)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 2**20:.1f} MiB, {len(encoded)} tensors)")


if __name__ == "__main__":
    main()
