#!/usr/bin/env python3
"""Rewrite a scaled-NVFP4 drafter GGUF as Q8_0 with the per-tensor scale folded into the weight.

ggml-sycl (e339c7d31, ggml-sycl.cpp:7416) rejects every op whose src0 carries a separate scale, so each NVFP4 MUL_MAT in
ggml-org's Lightning DSpark/DFlash GGUFs falls back to the CPU. Other tensors are copied unchanged.

usage: fold-nvfp4.py IN.gguf OUT.gguf
"""
import sys
import numpy as np
sys.path.insert(0, "/data/llm/build/llama.cpp-master-clean/gguf-py")
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as Q, GGUFValueType as V, quants

src, dst = sys.argv[1:]
R = GGUFReader(src)
T = {t.name: t for t in R.tensors}
folded = {n: n.removesuffix("weight") + "scale" for n, t in T.items() if t.tensor_type == Q.NVFP4}
assert folded and all(s in T and T[s].n_elements == 1 for s in folded.values())
assert {n for n in T if n.endswith(".scale")} == set(folded.values()), "unexpected extra scales"

w = GGUFWriter(dst, str(R.fields["general.architecture"].contents()))
for f in R.fields.values():
    if f.name.startswith(("GGUF.", "general.tensor_extra.")) or f.name in ("general.architecture", "general.file_type"): continue
    w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == V.ARRAY else None)
w.add_file_type(7)  # MOSTLY_Q8_0
worst = 0.0
for n, t in T.items():
    if n in folded:
        x = quants.dequantize(t.data, Q.NVFP4).astype(np.float32) * float(T[folded[n]].data.reshape(-1)[0])
        q = quants.quantize(x, Q.Q8_0)
        err = float(np.linalg.norm(quants.dequantize(q, Q.Q8_0) - x) / np.linalg.norm(x)); worst = max(worst, err)
        assert np.isfinite(x).all() and err < 0.02, (n, err)
        w.add_tensor(n, q, raw_dtype=Q.Q8_0)
    elif n not in folded.values():
        w.add_tensor(n, t.data, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
O = {t.name: t for t in GGUFReader(dst).tensors}
assert set(O) == set(T) - set(folded.values()) and all(list(O[n].shape) == list(T[n].shape) for n in O)
print(f"{dst}: folded {len(folded)} tensors, worst relative error {worst:.4f}, {len(O)} tensors")
