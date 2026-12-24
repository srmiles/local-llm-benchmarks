#!/usr/bin/env python3
"""Build Cascade 3 MTP draft GGUFs from Lightning's MTP GGUF as the template.

  distilled: head = MrKingLollipop oQ4e-MTP (MLX 4-bit affine, dequantized -> Q8_0)
  graft:     head = Lightning's own, unchanged
Both take token_embd / output / output_norm from the Cascade 3 GGUF: the draft graph uses its OWN copies
(src/models/nemotron-h-moe.cpp:25,147), so the stock Lightning file drafts with the wrong model's embeddings.

usage: make-mtp-gguf.py LIGHTNING_MTP.gguf CASCADE.gguf MTP_SHARD.safetensors OUT_DIR
"""
import json, struct, sys
import numpy as np
sys.path.insert(0, "/data/llm/build/llama.cpp-master-clean/gguf-py")
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q, GGUFValueType as V, quants

tmpl, target, shard, outdir = sys.argv[1:]
raw = np.memmap(shard, np.uint8, "r")
hlen = struct.unpack("<Q", raw[:8].tobytes())[0]
hdr = json.loads(raw[8:8 + hlen].tobytes())

def st(name):
    h = hdr[name]; a, b = h["data_offsets"]; buf = raw[8 + hlen + a:8 + hlen + b]
    if h["dtype"] == "BF16":
        x = (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)
    else:
        x = np.frombuffer(buf, {"F32": "<f4", "U32": "<u4"}[h["dtype"]])
    return x.reshape(h["shape"])

def tensor(base):
    """Plain weight, or MLX affine 4-bit/group 64: w = scale * q + bias, low nibble first."""
    if base + ".scales" not in hdr:
        return st(base + ".weight").astype(np.float32)
    w, s, b = st(base + ".weight"), st(base + ".scales"), st(base + ".biases")
    by = np.ascontiguousarray(w).view(np.uint8)
    q = np.stack([by & 15, by >> 4], -1).reshape(*w.shape[:-1], -1)
    assert q.shape[-1] == s.shape[-1] * 64, (base, q.shape, s.shape)
    q = q.reshape(*s.shape, 64).astype(np.float32)
    return (q * s[..., None] + b[..., None]).reshape(*w.shape[:-1], -1)

L0, L1 = "mtp.layers.0.", "mtp.layers.1."
MAP = {  # names per conversion/nemotron.py _MTP_SPECIAL_RENAMES
    "attn_k": L0 + "mixer.k_proj", "attn_q": L0 + "mixer.q_proj", "attn_v": L0 + "mixer.v_proj", "attn_output": L0 + "mixer.o_proj",
    "attn_norm": L0 + "norm", "nextn.eh_proj": L0 + "eh_proj", "nextn.enorm": L0 + "enorm", "nextn.hnorm": L0 + "hnorm",
    "post_attention_norm": L1 + "norm", "nextn.shared_head_norm": L1 + "final_layernorm", "ffn_gate_inp": L1 + "mixer.gate",
    "ffn_up_shexp": L1 + "mixer.shared_experts.up_proj", "ffn_down_shexp": L1 + "mixer.shared_experts.down_proj",
    "ffn_up_exps": L1 + "mixer.switch_mlp.fc1", "ffn_down_exps": L1 + "mixer.switch_mlp.fc2",
}
R, C = GGUFReader(tmpl), GGUFReader(target)
shared = {t.name: t for t in C.tensors if t.name in ("token_embd.weight", "output.weight", "output_norm.weight")}
assert len(shared) == 3
ref = {t.name: t for t in R.tensors}
new, used = {}, set()
for name, t in ref.items():
    if name in shared: continue
    key = name.removeprefix("blk.52.")
    if key == "exp_probs_b.bias":
        src = L1 + "mixer.gate.e_score_correction_bias"; x = st(src).astype(np.float32); used.add(src)
    else:
        base = MAP[key.removesuffix(".weight")]; x = tensor(base); used |= {k for k in hdr if k.startswith(base + ".")}
        if key in ("attn_q.weight", "attn_k.weight"):  # llama.cpp stores Q/K rows permuted (LlamaModel.permute)
            nh = 32 if key == "attn_q.weight" else 2
            x = x.reshape(nh, 2, x.shape[0] // nh // 2, -1).swapaxes(1, 2).reshape(x.shape)
    old = quants.dequantize(t.data, t.tensor_type).reshape(-1)
    assert x.size == old.size and x.shape == tuple(int(d) for d in reversed(t.shape) )[-x.ndim:], (name, x.shape, t.shape)
    assert np.isfinite(x).all(), name
    f, n = x.reshape(-1).astype(np.float64), old.astype(np.float64)
    cos = float(f @ n / (np.linalg.norm(f) * np.linalg.norm(n) + 1e-30))
    print(f"{name:40s} cos vs Lightning {cos:.4f}", flush=True)
    assert cos > 0.9, f"{name}: layout mismatch"  # distilled from Lightning's head, so every tensor must still resemble it
    new[name] = x
left = set(hdr) - used - {"__metadata__"}
assert not left, left

def write(path, title, head):
    w = GGUFWriter(path, "nemotron_h_moe")
    for f in R.fields.values():
        if f.name.startswith("GGUF.") or f.name in ("general.architecture", "general.name"): continue
        w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == V.ARRAY else None)
    w.add_name(title)
    for name, t in ref.items():
        if name in shared:
            s = shared[name]; w.add_tensor(name, np.ascontiguousarray(s.data).reshape(-1, s.data.shape[-1]) if s.data.ndim > 1 else s.data, raw_dtype=s.tensor_type)
        elif head is None: w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
        else: w.add_tensor(name, quants.quantize(head[name], t.tensor_type), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    chk = {t.name: (t.tensor_type, [int(d) for d in t.shape if d != 1]) for t in GGUFReader(path).tensors}
    for n, t in ref.items(): assert chk[n][1] == [int(d) for d in t.shape if d != 1], (n, chk[n], t.shape)
    print("wrote", path, flush=True)

write(f"{outdir}/mtp-cascade3-distilled-Q8_0.gguf", "Cascade 3 distilled MTP head", new)
write(f"{outdir}/mtp-cascade3-graft-Q8_0.gguf", "Lightning MTP head + Cascade 3 embeddings", None)
