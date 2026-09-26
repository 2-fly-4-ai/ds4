#!/usr/bin/env python3
"""Independently compare every exported NVFP4 byte/scale with source weights.

This intentionally does not import the packing routine under test. It also
checks the matching BF16 MTP export, including Qwen's +1 norm convention.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors import safe_open

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--src", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--mtp", type=Path, required=True)
p.add_argument("--llama-cpp", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.llama_cpp / "gguf-py"))
import gguf

index = json.loads((a.src / "model.safetensors.index.json").read_text())["weight_map"]
files = {name: safe_open(a.src / name, framework="pt", device="cpu") for name in set(index.values())}


def source(name):
    return files[index[name]].get_tensor(name)


reader = gguf.GGUFReader(a.model)
target = {t.name: t for t in reader.tensors}
count = 0
for name in index:
    if not name.endswith(".weight") or source(name).dtype != torch.uint8:
        continue
    if name == "lm_head.weight":
        mapped = "output.weight"
    elif name.startswith("model.language_model.layers.") and ".mlp." in name:
        parts = name.split(".")
        mapped = f"blk.{parts[3]}.ffn_{parts[5].removesuffix('_proj')}.weight"
    else:
        raise AssertionError(f"Unexpected packed tensor {name}; audit mapping needs review")
    t = target[mapped]
    assert t.tensor_type == gguf.GGMLQuantizationType.NVFP4
    w = source(name).numpy()
    s = source(name.removesuffix(".weight") + ".weight_scale").view(torch.uint8).numpy()
    blocks = np.asarray(t.data).reshape(w.shape[0], -1, 36)
    np.testing.assert_array_equal(blocks[:, :, :32].reshape(w.shape), w)
    np.testing.assert_array_equal(blocks[:, :, 32:].reshape(s.shape), s)
    gs = source(name.removesuffix(".weight") + ".weight_scale_2").float().numpy().reshape(-1)
    np.testing.assert_array_equal(target[mapped.removesuffix(".weight") + ".nvfp4_gs"].data.reshape(-1), gs)
    count += 1
assert count == 193, count
assert sum(t.tensor_type == gguf.GGMLQuantizationType.NVFP4 for t in reader.tensors) == count
print(f"PASS: all {count} NVFP4 matrices and global scales preserve source bits")

mtp = {t.name: t for t in gguf.GGUFReader(a.mtp).tensors}
mapping = {
    "fc": "nextn.eh_proj", "pre_fc_norm_embedding": "nextn.enorm",
    "pre_fc_norm_hidden": "nextn.hnorm", "norm": "nextn.shared_head_norm",
    "layers.0.input_layernorm": "attn_norm", "layers.0.post_attention_layernorm": "post_attention_norm",
    "layers.0.self_attn.q_proj": "attn_q", "layers.0.self_attn.k_proj": "attn_k",
    "layers.0.self_attn.v_proj": "attn_v", "layers.0.self_attn.o_proj": "attn_output",
    "layers.0.self_attn.q_norm": "attn_q_norm", "layers.0.self_attn.k_norm": "attn_k_norm",
    "layers.0.mlp.gate_proj": "ffn_gate", "layers.0.mlp.up_proj": "ffn_up",
    "layers.0.mlp.down_proj": "ffn_down",
}
assert len(mtp) == 15, list(mtp)
for name, mapped in mapping.items():
    t = mtp["blk.64." + mapped + ".weight"]
    v = source("mtp." + name + ".weight")
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        np.testing.assert_array_equal(t.data.view(np.uint16).reshape(-1), v.view(torch.uint16).numpy().reshape(-1))
    else:
        assert t.tensor_type == gguf.GGMLQuantizationType.F32
        expected = v.float()
        # Qwen RMSNorm weights are offsets from identity in Transformers.
        if ("mtp." + name + ".weight").endswith("norm.weight") or name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            expected = expected + 1
        np.testing.assert_array_equal(t.data.reshape(-1), expected.numpy().reshape(-1))
print("PASS: all 15 MTP tensors match their own source checkpoint")
