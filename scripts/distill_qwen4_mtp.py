#!/usr/bin/env python3
"""
Qwen4-35B-A3B MTP Head (blk.40) Exact MLX Model, Parity Verifier, Distiller, and GGUF Patcher.

100% lossless on the main model: ONLY blk.40.* (the speculative MTP predictor) is ever modified.
Trunk layers blk.0..39, embeddings, and lm_head remain bit-for-bit untouched.
"""
import argparse
import math
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

# GGUF tensor types used in Qwen4-35B blk.40 + token_embd + output.weight
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_BF16 = 30
GGML_MXFP4 = 39

MXFP4_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=np.float32)

# Mapping between MLX attribute name and GGUF blk.40 tensor name (all 26 always-active trainable tensors)
TRAINABLE_MAP = {
    'enorm': 'blk.40.nextn.enorm.weight',
    'hnorm': 'blk.40.nextn.hnorm.weight',
    'eh_proj': 'blk.40.nextn.eh_proj.weight',
    'hc_attn_norm': 'blk.40.hc_attn_norm.weight',
    'hc_attn_down': 'blk.40.hc_attn_down.weight',
    'hc_attn_up': 'blk.40.hc_attn_up.weight',
    'hc_attn_inject': 'blk.40.hc_attn_inject.weight',
    'attn_q': 'blk.40.attn_q.weight',
    'attn_k': 'blk.40.attn_k.weight',
    'attn_v': 'blk.40.attn_v.weight',
    'attn_q_norm': 'blk.40.attn_q_norm.weight',
    'attn_k_norm': 'blk.40.attn_k_norm.weight',
    'attn_output': 'blk.40.attn_output.weight',
    'hc_ffn_norm': 'blk.40.hc_ffn_norm.weight',
    'hc_ffn_down': 'blk.40.hc_ffn_down.weight',
    'hc_ffn_up': 'blk.40.hc_ffn_up.weight',
    'hc_ffn_inject': 'blk.40.hc_ffn_inject.weight',
    'ffn_gate_inp': 'blk.40.ffn_gate_inp.weight',
    'ffn_gate_inp_shexp': 'blk.40.ffn_gate_inp_shexp.weight',
    'ffn_gate_shexp': 'blk.40.ffn_gate_shexp.weight',
    'ffn_up_shexp': 'blk.40.ffn_up_shexp.weight',
    'ffn_down_shexp': 'blk.40.ffn_down_shexp.weight',
    'hc_head_norm': 'blk.40.nextn.hc_head_norm.weight',
    'hc_head_down': 'blk.40.nextn.hc_head_down.weight',
    'hc_head_up': 'blk.40.nextn.hc_head_up.weight',
}


def _rstr(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')


def _skip_kv(f, t):
    if t in (0, 1, 7):
        f.read(1)
    elif t in (2, 3):
        f.read(2)
    elif t in (4, 5, 6):
        f.read(4)
    elif t in (10, 11, 12):
        f.read(8)
    elif t == 8:
        _rstr(f)
    elif t == 9:
        et, cnt = struct.unpack('<IQ', f.read(12))
        for _ in range(cnt):
            _skip_kv(f, et)


def parse_gguf_index(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == b'GGUF', f'bad magic {magic}'
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        align = 32
        for _ in range(nkv):
            k = _rstr(f)
            vt = struct.unpack('<I', f.read(4))[0]
            if k == 'general.alignment' and vt == 4:
                align = struct.unpack('<I', f.read(4))[0]
            else:
                _skip_kv(f, vt)
        tensors = {}
        for _ in range(nt):
            name = _rstr(f)
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
            ttype, off = struct.unpack('<IQ', f.read(12))
            tensors[name] = (dims, ttype, off)
        data_start = ((f.tell() + align - 1) // align) * align
    return data_start, tensors


def dequantize_bytes(raw: bytes, dims, ttype: int) -> np.ndarray:
    shape = tuple(dims[::-1])
    n_elems = int(np.prod(shape))
    if ttype == GGML_F32:
        return np.frombuffer(raw, dtype=np.float32, count=n_elems).reshape(shape).copy()
    if ttype == GGML_F16:
        return np.frombuffer(raw, dtype=np.float16, count=n_elems).astype(np.float32).reshape(shape)
    if ttype == GGML_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16, count=n_elems)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if ttype == GGML_Q8_0:
        nb = n_elems // 32
        arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
        d = arr[:, :2].copy().view(np.float16).astype(np.float32)
        qs = arr[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape)
    if ttype == GGML_MXFP4:
        nb = n_elems // 32
        arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 17).reshape(nb, 17)
        e = arr[:, 0].astype(np.uint32)
        bits = np.where(e == 0, np.uint32(0x00400000), e << np.uint32(23))
        d = bits.view(np.float32)[:, None]
        qs = arr[:, 1:]
        lo = MXFP4_LUT[qs & 0x0F]
        hi = MXFP4_LUT[qs >> 4]
        out = np.concatenate([lo, hi], axis=1) * d
        return out.reshape(shape)
    if ttype == GGML_Q4_K:
        nb = n_elems // 256
        arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
        d = arr[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc = arr[:, 4:16]
        qs = arr[:, 16:144]
        scales = np.empty((nb, 8), dtype=np.float32)
        mins = np.empty((nb, 8), dtype=np.float32)
        for j in range(4):
            scales[:, j] = sc[:, j] & 63
            mins[:, j] = sc[:, j + 4] & 63
        for j in range(4, 8):
            scales[:, j] = (sc[:, j + 4] & 0x0F) | ((sc[:, j - 4] & 0xC0) >> 2)
            mins[:, j] = (sc[:, j + 4] >> 4) | ((sc[:, j] & 0xC0) >> 2)
        out = np.empty((nb, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32:(g + 1) * 32]
            out[:, g * 64:g * 64 + 32] = (d * scales[:, 2 * g:2 * g + 1]) * (q & 0x0F) - (dmin * mins[:, 2 * g:2 * g + 1])
            out[:, g * 64 + 32:(g + 1) * 64] = (d * scales[:, 2 * g + 1:2 * g + 2]) * (q >> 4) - (dmin * mins[:, 2 * g + 1:2 * g + 2])
        return out.reshape(shape)
    raise ValueError(f'unsupported ttype {ttype}')


def tensor_nbytes(dims, ttype: int) -> int:
    n = int(np.prod(dims))
    if ttype == GGML_F32:
        return n * 4
    if ttype in (GGML_F16, GGML_BF16):
        return n * 2
    if ttype == GGML_Q8_0:
        return (n // 32) * 34
    if ttype == GGML_Q4_K:
        return (n // 256) * 144
    if ttype == GGML_MXFP4:
        return (n // 32) * 17
    raise ValueError(f'unsupported ttype {ttype}')


def quantize_to_bytes(arr_f32: np.ndarray, ttype: int) -> bytes:
    x = np.asarray(arr_f32, dtype=np.float32)
    if ttype == GGML_F32:
        return x.tobytes()
    if ttype == GGML_F16:
        return x.astype(np.float16).tobytes()
    if ttype == GGML_Q8_0:
        flat = x.reshape(-1, 32)
        amax = np.max(np.abs(flat), axis=1, keepdims=True)
        d = amax / 127.0
        d16 = d.astype(np.float16)
        d32 = d16.astype(np.float32)
        inv = np.where(d32 > 0.0, 1.0 / d32, 0.0)
        q = np.clip(np.rint(flat * inv), -127, 127).astype(np.int8)
        out = np.empty((flat.shape[0], 34), dtype=np.uint8)
        out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
        out[:, 2:] = q.view(np.uint8)
        return out.tobytes()
    raise ValueError(f'quantize unsupported for ttype {ttype}')


def load_gguf_tensor(f, data_start, tensors, name) -> np.ndarray:
    dims, ttype, off = tensors[name]
    f.seek(data_start + off)
    raw = f.read(tensor_nbytes(dims, ttype))
    return dequantize_bytes(raw, dims, ttype)


def rmsnorm(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv * w.astype(mx.float32)).astype(x.dtype)


def apply_rope_neox_1d(x: mx.array, n_rot: int = 64, base: float = 10_000_000.0, pos_offset: int = 0) -> mx.array:
    T = x.shape[0]
    nh = n_rot // 2
    inv_freq = 1.0 / (base ** (mx.arange(0, n_rot, 2, dtype=mx.float32) / float(n_rot)))
    pos = (mx.arange(0, T, dtype=mx.float32) + float(pos_offset))[:, None]
    theta = pos * inv_freq[None, :]
    c = mx.cos(theta)[:, None, :]
    s = mx.sin(theta)[:, None, :]
    xf = x.astype(mx.float32)
    x0 = xf[..., :nh]
    x1 = xf[..., nh:n_rot]
    return mx.concatenate([x0 * c - x1 * s, x0 * s + x1 * c, xf[..., n_rot:]], axis=-1).astype(x.dtype)


class Qwen4MTPBlock(nn.Module):
    """Exact differentiable MLX mirror of ds4's blk.40 (Qwen4-35B-A3B MTP head)."""

    def __init__(self, weights_dict):
        super().__init__()
        self.E = 2048
        self.hc = 4
        self.H = 16
        self.Hkv = 2
        self.D = 256
        self.n_rot = 64
        self.n_expert = 256
        self.n_used = 8
        self.eps = 1e-6

        for attr, gname in TRAINABLE_MAP.items():
            setattr(self, attr, mx.array(weights_dict[gname], dtype=mx.float32))

        # Frozen routed experts stored transposed in float16 (~1.6 GB)
        self._routed_gate_T = mx.transpose(mx.array(weights_dict['blk.40.ffn_gate_exps.weight'], dtype=mx.float16), (0, 2, 1))
        self._routed_up_T = mx.transpose(mx.array(weights_dict['blk.40.ffn_up_exps.weight'], dtype=mx.float16), (0, 2, 1))
        self._routed_down_T = mx.transpose(mx.array(weights_dict['blk.40.ffn_down_exps.weight'], dtype=mx.float16), (0, 2, 1))
        mx.eval(self._routed_gate_T, self._routed_up_T, self._routed_down_T)
        self.freeze(keys=['_routed_gate_T', '_routed_up_T', '_routed_down_T'], recurse=False)

    def hc_mix(self, R, norm_w, down_w, up_w, inject_w=None):
        T = R.shape[0]
        inv = mx.rsqrt(mx.mean(R * R, axis=-1, keepdims=True) + self.eps)
        xn = R * inv * norm_w.reshape(1, self.hc, self.E)
        xn_flat = xn.reshape(T, self.hc * self.E)
        lo = xn_flat @ down_w.T
        gate_u = mx.sigmoid(nn.silu(lo / float(self.hc)) @ up_w.T).reshape(T, self.hc, self.E)
        mixed = mx.mean(gate_u * xn, axis=1)
        inj = 2.0 * mx.sigmoid((xn_flat @ inject_w.T) / float(self.hc)) if inject_w is not None else None
        return mixed, inj

    def forward_seq(self, R_in: mx.array, e_in: mx.array, zero_prefix_kv: int = 0, pos_offset: int = 0):
        T = R_in.shape[0]
        e_n = rmsnorm(e_in, self.enorm, self.eps)
        R_flat = R_in.reshape(T, self.hc * self.E)
        inv_r = mx.rsqrt(mx.mean(R_flat * R_flat, axis=-1, keepdims=True) + self.eps)
        R_n = (R_flat * inv_r * self.hnorm[None, :]).reshape(T, self.hc, self.E)
        R = (e_n @ self.eh_proj[:, :self.E].T)[:, None, :] + (R_n @ self.eh_proj[:, self.E:].T)

        mixed, inj = self.hc_mix(R, self.hc_attn_norm, self.hc_attn_down, self.hc_attn_up, self.hc_attn_inject)
        qg = (mixed @ self.attn_q.T).reshape(T, self.H, 2, self.D)
        q = apply_rope_neox_1d(rmsnorm(qg[:, :, 0, :], self.attn_q_norm, self.eps), self.n_rot, 10_000_000.0, pos_offset)
        gate = qg[:, :, 1, :]
        k = apply_rope_neox_1d(rmsnorm((mixed @ self.attn_k.T).reshape(T, self.Hkv, self.D), self.attn_k_norm, self.eps),
                               self.n_rot, 10_000_000.0, pos_offset)
        v = (mixed @ self.attn_v.T).reshape(T, self.Hkv, self.D)
        if zero_prefix_kv > 0:
            kv_mask = (mx.arange(T) >= zero_prefix_kv).astype(mx.float32)[:, None, None]
            k = k * kv_mask
            v = v * kv_mask

        attn_o = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None],
            scale=1.0 / math.sqrt(self.D), mask='causal'
        )[0].transpose(1, 0, 2)
        attn_o = (attn_o * mx.sigmoid(gate)).reshape(T, self.H * self.D)
        R = R + inj[:, :, None] * (attn_o @ self.attn_output.T)[:, None, :]

        mixed, inj = self.hc_mix(R, self.hc_ffn_norm, self.hc_ffn_down, self.hc_ffn_up, self.hc_ffn_inject)
        router_probs = mx.softmax(mixed @ self.ffn_gate_inp.T, axis=-1)
        top_idx = mx.stop_gradient(mx.argpartition(-router_probs, kth=self.n_used - 1, axis=-1)[:, :self.n_used])
        top_w = mx.take_along_axis(router_probs, top_idx, axis=-1)
        top_w = top_w / mx.sum(top_w, axis=-1, keepdims=True)

        x_f16 = mixed.astype(mx.float16)[:, None, None, :]
        g_out = mx.gather_mm(x_f16, self._routed_gate_T, rhs_indices=top_idx)[:, :, 0, :].astype(mx.float32)
        u_out = mx.gather_mm(x_f16, self._routed_up_T, rhs_indices=top_idx)[:, :, 0, :].astype(mx.float32)
        mid = (nn.silu(g_out) * u_out).astype(mx.float16)[:, :, None, :]
        d_out = mx.gather_mm(mid, self._routed_down_T, rhs_indices=top_idx)[:, :, 0, :].astype(mx.float32)
        routed = mx.sum(d_out * top_w[:, :, None], axis=1)

        sh_gate = mx.sigmoid(mixed @ self.ffn_gate_inp_shexp)[:, None]
        sh_mid = nn.silu(mixed @ self.ffn_gate_shexp.T) * (mixed @ self.ffn_up_shexp.T)
        sh_out = sh_gate * (sh_mid @ self.ffn_down_shexp.T)

        R = R + inj[:, :, None] * (routed + sh_out)[:, None, :]
        h_mtp, _ = self.hc_mix(R, self.hc_head_norm, self.hc_head_down, self.hc_head_up, None)
        return h_mtp, R


def load_blk40_and_heads(gguf_path):
    t0 = time.time()
    data_start, tensors = parse_gguf_index(gguf_path)
    blk40_names = [k for k in tensors if k.startswith('blk.40.')]
    w = {}
    with open(gguf_path, 'rb') as f:
        for k in blk40_names:
            w[k] = load_gguf_tensor(f, data_start, tensors, k)
        emb = load_gguf_tensor(f, data_start, tensors, 'token_embd.weight')
        out_w = load_gguf_tensor(f, data_start, tensors, 'output.weight')
    print(f'Loaded {len(blk40_names)} blk.40 tensors + token_embd + output.weight in {time.time()-t0:.2f}s', flush=True)
    return data_start, tensors, w, mx.array(emb, dtype=mx.float16), mx.array(out_w, dtype=mx.float16)


def read_dump_records(path, min_len=32):
    recs = []
    with open(path, 'rb') as f:
        while True:
            peek = f.read(4)
            if not peek or len(peek) < 4:
                break
            magic = struct.unpack('<I', peek)[0]
            if magic == 0x4D545032:
                T, prompt_len, E, hc = struct.unpack('<4I', f.read(16))
            elif magic == 0x4D545031:
                T, E, hc = struct.unpack('<3I', f.read(12))
                prompt_len = 0
            else:
                raise ValueError(f'bad magic {hex(magic)}')
            toks = np.frombuffer(f.read(T * 4), dtype=np.int32).copy()
            R = np.frombuffer(f.read(T * hc * E * 2), dtype=np.float16).reshape(T, hc, E).copy()
            H = np.frombuffer(f.read(T * E * 2), dtype=np.float16).reshape(T, E).copy()
            if T >= min_len:
                recs.append((prompt_len, toks, R, H))
    return recs


def kl_and_metrics_chunked(h_pred: mx.array, h_tgt: mx.array, out_w: mx.array, chunk=96):
    """Exact full-vocab KL(trunk||mtp) at T=1.0 and T=0.7, plus cosine loss."""
    N = h_pred.shape[0]
    kl1_sum = mx.array(0.0, dtype=mx.float32)
    kl07_sum = mx.array(0.0, dtype=mx.float32)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        lp = (h_pred[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32)
        lt = mx.stop_gradient((h_tgt[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32))
        # T = 1.0 forward KL
        log_pt = lt - mx.logsumexp(lt, axis=-1, keepdims=True)
        pt = mx.exp(log_pt)
        log_qp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        kl1_sum = kl1_sum + mx.sum(pt * (log_pt - log_qp))
        # T = 0.7 forward KL (sharpens top-1 & typical sampling acceptance!)
        lt7 = lt * (1.0 / 0.7)
        lp7 = lp * (1.0 / 0.7)
        log_pt7 = lt7 - mx.logsumexp(lt7, axis=-1, keepdims=True)
        pt7 = mx.exp(log_pt7)
        log_qp7 = lp7 - mx.logsumexp(lp7, axis=-1, keepdims=True)
        kl07_sum = kl07_sum + mx.sum(pt7 * (log_pt7 - log_qp7))
    kl1 = kl1_sum / float(N)
    kl07 = kl07_sum / float(N)
    # Cosine alignment on hidden states
    hp_n = h_pred / (mx.linalg.norm(h_pred, axis=-1, keepdims=True) + 1e-6)
    ht_n = mx.stop_gradient(h_tgt / (mx.linalg.norm(h_tgt, axis=-1, keepdims=True) + 1e-6))
    cos_loss = mx.mean(1.0 - mx.sum(hp_n * ht_n, axis=-1))
    return kl1, kl07, cos_loss


def evaluate_split(model: Qwen4MTPBlock, recs, emb, out_w, use_zero_prompt_kv=True):
    tot_n = 0
    top1_d1 = 0.0
    acc1_d1 = 0.0
    acc07_d1 = 0.0
    kl1_d1 = 0.0
    top1_d2 = 0.0
    acc07_d2 = 0.0
    tot_n2 = 0
    for prompt_len, toks, R_all, H_all in recs:
        T = len(toks)
        split = prompt_len if use_zero_prompt_kv else 0
        R_in = mx.array(R_all[:-1], dtype=mx.float32)
        e_in = emb[mx.array(toks[1:])].astype(mx.float32)
        h1, R1 = model.forward_seq(R_in, e_in, zero_prefix_kv=split)
        # Always score strictly on assistant generation tokens (t >= prompt_len)!
        st = max(16, prompt_len)
        hp = h1[st:]
        ht = mx.array(H_all[st + 1:], dtype=mx.float32)
        N = hp.shape[0]
        if N <= 4:
            continue
        for s in range(0, N, 96):
            e = min(N, s + 96)
            lp = (hp[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32)
            lt = (ht[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32)
            log_pt = lt - mx.logsumexp(lt, axis=-1, keepdims=True)
            log_qp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            pt = mx.exp(log_pt); qp = mx.exp(log_qp)
            kl1_d1 += float(mx.sum(pt * (log_pt - log_qp)))
            top1_d1 += float(mx.sum((mx.argmax(lp, axis=-1) == mx.argmax(lt, axis=-1)).astype(mx.float32)))
            acc1_d1 += float(mx.sum(mx.minimum(pt, qp)))
            pt7 = mx.softmax(lt * (1.0 / 0.7), axis=-1)
            qp7 = mx.softmax(lp * (1.0 / 0.7), axis=-1)
            acc07_d1 += float(mx.sum(mx.minimum(pt7, qp7)))
        tot_n += N

        # Depth-2 chained evaluation
        e_in2 = emb[mx.array(toks[2:])].astype(mx.float32)
        h2, _ = model.forward_seq(R1[:-1], e_in2, zero_prefix_kv=split, pos_offset=1)
        hp2 = h2[st:]
        ht2 = mx.array(H_all[st + 2:], dtype=mx.float32)
        N2 = hp2.shape[0]
        for s in range(0, N2, 96):
            e = min(N2, s + 96)
            lp = (hp2[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32)
            lt = (ht2[s:e].astype(mx.float16) @ out_w.T).astype(mx.float32)
            top1_d2 += float(mx.sum((mx.argmax(lp, axis=-1) == mx.argmax(lt, axis=-1)).astype(mx.float32)))
            pt7 = mx.softmax(lt * (1.0 / 0.7), axis=-1)
            qp7 = mx.softmax(lp * (1.0 / 0.7), axis=-1)
            acc07_d2 += float(mx.sum(mx.minimum(pt7, qp7)))
        tot_n2 += N2
        mx.eval()

    return {
        'n': tot_n,
        'd1_top1': 100.0 * top1_d1 / tot_n,
        'd1_acc07': 100.0 * acc07_d1 / tot_n,
        'd1_acc10': 100.0 * acc1_d1 / tot_n,
        'd1_kl': kl1_d1 / tot_n,
        'd2_top1': 100.0 * top1_d2 / tot_n2,
        'd2_acc07': 100.0 * acc07_d2 / tot_n2,
    }


def train_mtp(args):
    data_start, tensors, w, emb, out_w = load_blk40_and_heads(args.gguf)
    train_recs = read_dump_records(args.train_data)
    val_recs = read_dump_records(args.val_data)
    print(f'Train sequences: {len(train_recs)} ({sum(len(r[1])-r[0] for r in train_recs)} assistant gen toks), '
          f'Val sequences: {len(val_recs)} ({sum(len(r[1])-r[0] for r in val_recs)} assistant gen toks)', flush=True)

    model = Qwen4MTPBlock(w)
    anchor = {k: mx.array(getattr(model, k)) for k in TRAINABLE_MAP}
    mx.eval(*anchor.values())

    base_live = evaluate_split(model, val_recs, emb, out_w, use_zero_prompt_kv=True)
    base_full = evaluate_split(model, val_recs, emb, out_w, use_zero_prompt_kv=False)
    print(f"[BASELINE LIVE-KV] d1 top1={base_live['d1_top1']:.2f}% acc0.7={base_live['d1_acc07']:.2f}% "
          f"acc1.0={base_live['d1_acc10']:.2f}% KL={base_live['d1_kl']:.4f} | "
          f"d2 top1={base_live['d2_top1']:.2f}% acc0.7={base_live['d2_acc07']:.2f}%", flush=True)
    print(f"[BASELINE FULL-KV] d1 top1={base_full['d1_top1']:.2f}% acc0.7={base_full['d1_acc07']:.2f}% "
          f"acc1.0={base_full['d1_acc10']:.2f}% KL={base_full['d1_kl']:.4f} | "
          f"d2 top1={base_full['d2_top1']:.2f}% acc0.7={base_full['d2_acc07']:.2f}%", flush=True)

    total_steps = args.epochs * len(train_recs)
    warmup = max(8, len(train_recs) // 2)

    def lr_for_step(step):
        if step < warmup:
            return args.lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    opt = optim.AdamW(learning_rate=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def loss_fn(model, R_in, e1, e2, H1, H2, zero_kv, score_start):
        h1, R1 = model.forward_seq(R_in, e1, zero_prefix_kv=zero_kv)
        kl1, kl07, cos1 = kl_and_metrics_chunked(h1[score_start:], H1[score_start:], out_w, chunk=96)
        loss = kl1 + 0.5 * kl07 + 0.1 * cos1
        if args.d2_weight > 0.0:
            h2, _ = model.forward_seq(R1[:-1], e2, zero_prefix_kv=zero_kv, pos_offset=1)
            kl1_2, kl07_2, cos2 = kl_and_metrics_chunked(h2[score_start:], H2[score_start:], out_w, chunk=96)
            loss = loss + args.d2_weight * (kl1_2 + 0.5 * kl07_2 + 0.1 * cos2)
        if args.anchor_l2 > 0.0:
            anc = mx.array(0.0, dtype=mx.float32)
            for k, w0 in anchor.items():
                d = getattr(model, k) - w0
                anc = anc + mx.sum(d * d)
            loss = loss + args.anchor_l2 * anc
        return loss, (kl1, kl07)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(42)
    best_score = -1.0
    best_weights = None
    step = 0

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        order = rng.permutation(len(train_recs))
        ep_kl = 0.0
        for idx_i in order:
            prompt_len, toks, R_all, H_all = train_recs[int(idx_i)]
            if args.kv_mode == 'zero_only':
                zero_kv = prompt_len
            elif args.kv_mode == 'zero_mix':
                zero_kv = prompt_len if rng.random() < 0.7 else 0
            else:
                zero_kv = 0
            score_start = max(8, prompt_len)
            R_in = mx.array(R_all[:-1], dtype=mx.float32)
            e1 = emb[mx.array(toks[1:])].astype(mx.float32)
            e2 = emb[mx.array(toks[2:])].astype(mx.float32)
            H1 = mx.array(H_all[1:], dtype=mx.float32)
            H2 = mx.array(H_all[2:], dtype=mx.float32)

            opt.learning_rate = lr_for_step(step)
            (loss, (kl1, kl07)), grads = loss_and_grad(model, R_in, e1, e2, H1, H2, zero_kv, score_start)
            grads, gnorm = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss, kl1)
            ep_kl += float(kl1)
            step += 1

        vl = evaluate_split(model, val_recs, emb, out_w, use_zero_prompt_kv=True)
        vf = evaluate_split(model, val_recs, emb, out_w, use_zero_prompt_kv=False)
        # Select best checkpoint on LIVE-KV (exact match to ds4 runtime!)
        score = vl['d1_acc07'] + 0.5 * vl['d1_top1'] + 0.35 * vl['d2_acc07'] - 2.0 * vl['d1_kl']
        print(f"Epoch {ep:2d}/{args.epochs} ({time.time()-t_ep:.1f}s) train_kl={ep_kl/len(train_recs):.4f} | "
              f"LIVE d1_top1={vl['d1_top1']:.2f}% acc0.7={vl['d1_acc07']:.2f}% KL={vl['d1_kl']:.4f} d2_acc0.7={vl['d2_acc07']:.2f}% | "
              f"FULL d1_top1={vf['d1_top1']:.2f}% acc0.7={vf['d1_acc07']:.2f}% KL={vf['d1_kl']:.4f}",
              flush=True)
        if score > best_score:
            best_score = score
            best_weights = {gname: np.array(getattr(model, attr), dtype=np.float32)
                            for attr, gname in TRAINABLE_MAP.items()}

    if args.save_npz and best_weights is not None:
        np.savez(args.save_npz, **best_weights)
        print(f'Saved best distilled blk.40 weights to {args.save_npz}', flush=True)

    if args.patch_out and best_weights is not None:
        patch_gguf(args.gguf, args.patch_out, best_weights)


def patch_gguf(src_gguf: str, dst_gguf: str, weights_dict: dict):
    data_start, tensors = parse_gguf_index(src_gguf)
    if os.path.exists(dst_gguf):
        os.unlink(dst_gguf)
    # Fast APFS CoW clone!
    subprocess.run(['cp', '-c', src_gguf, dst_gguf], check=True)
    with open(dst_gguf, 'r+b') as f:
        for gname, arr in weights_dict.items():
            dims, ttype, off = tensors[gname]
            expected_shape = tuple(dims[::-1])
            assert arr.shape == expected_shape, f'{gname}: shape {arr.shape} != {expected_shape}'
            raw = quantize_to_bytes(arr, ttype)
            nbytes = tensor_nbytes(dims, ttype)
            assert len(raw) == nbytes, f'{gname}: len {len(raw)} != {nbytes}'
            f.seek(data_start + off)
            f.write(raw)
    print(f'Patched {len(weights_dict)} blk.40 tensors into CoW clone {dst_gguf}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--train-data', default='/tmp/qwen4_mtp_dataset/train.bin')
    ap.add_argument('--val-data', default='/tmp/qwen4_mtp_dataset/val.bin')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--anchor-l2', type=float, default=1e-4)
    ap.add_argument('--d2-weight', type=float, default=0.35)
    ap.add_argument('--kv-mode', choices=['full', 'zero_mix', 'zero_only'], default='zero_mix')
    ap.add_argument('--save-npz', default='/tmp/qwen4_mtp_distilled.npz')
    ap.add_argument('--patch-out', default='')
    args = ap.parse_args()
    if args.train:
        train_mtp(args)
