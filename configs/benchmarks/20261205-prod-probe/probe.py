#!/usr/bin/env python3
"""Embed / rerank production probe for the README cards.
usage: probe.py embed  --port 8004 [--runs 10]   -> single 1,800-token embed tok/s + batch-64 emb/s
       probe.py rerank --port 8008 [--runs 10]   -> 25-pair /rerank latency (ms)
Prints one JSON line. Medians over --runs after 2 warmups. Run on the host (localhost)."""
import argparse, json, statistics, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["embed", "rerank"])
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--runs", type=int, default=10)
a = ap.parse_args()
URL = f"http://localhost:{a.port}"
WORDS = ("the quick brown fox jumps over the lazy dog while a graphics processor renders "
         "parallel workloads across many execution units in a modern accelerator ").split()

def text(n_words, seed=0):
    return " ".join(WORDS[(i + seed) % len(WORDS)] for i in range(n_words))

def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return d, time.perf_counter() - t0

def timed(fn):
    for _ in range(2):
        fn()
    return [fn() for _ in range(a.runs)]

if a.mode == "embed":
    long = text(1500)  # ~1,800 tokens with this vocabulary; actual count read from usage
    def one():
        d, dt = post("/v1/embeddings", {"input": long})
        return d["usage"]["prompt_tokens"], dt
    r = timed(one)
    toks = r[0][0]
    single = statistics.median(t / dt for t, dt in r)
    batch = [text(200, s) for s in range(64)]
    def many():
        d, dt = post("/v1/embeddings", {"input": batch})
        assert len(d["data"]) == 64
        return dt
    b = timed(many)
    print(json.dumps({"mode": "embed", "port": a.port, "single_tokens": toks, "single_tok_s": round(single, 1),
                      "batch64_emb_s": round(64 / statistics.median(b), 1), "runs": a.runs}))
else:
    q = "how do graphics processors accelerate parallel workloads"
    texts = [text(60, s) for s in range(25)]
    def one():
        d, dt = post("/rerank", {"query": q, "texts": texts})
        assert len(d) == 25
        return dt
    r = timed(one)
    print(json.dumps({"mode": "rerank", "port": a.port, "pairs": 25, "median_ms": round(1000 * statistics.median(r), 1),
                      "min_ms": round(1000 * min(r), 1), "runs": a.runs}))

