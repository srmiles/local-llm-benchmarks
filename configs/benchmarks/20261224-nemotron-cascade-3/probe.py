#!/usr/bin/env python3
"""2x2 probe: sampling (chat vs code) x workload (code vs prose) against :8011.
Reports decode tok/s and MTP acceptance scraped from the server log per task."""
import json, subprocess, sys, time, urllib.request, os, re, glob

URL = "http://localhost:8020"
MODEL = "nemotron-3.5-lightning-30b-a3b"

def build_context(target_chars=70000):
    """Realistic code context from real source on the box."""
    buf, seen = [], 0
    pats = ["/data/llm/benchmarks/*.py", "/data/llm/launch/*.sh", "/data/llm/benchmarks/*.sh"]
    files = sorted({f for p in pats for f in glob.glob(p)})
    for f in files:
        try: t = open(f, errors="ignore").read()
        except Exception: continue
        buf.append(f"\n\n### FILE: {f}\n```\n{t}\n```")
        seen += len(t)
        if seen > target_chars: break
    return "".join(buf)

CTX = build_context()

CODE_TASK = ("Here is the current benchmarking codebase:\n" + CTX +
    "\n\nWrite a new Python module `spec_probe.py` that measures speculative-decoding "
    "acceptance as a function of generation length. It must: parse llama-server logs for "
    "`draft acceptance` lines, bucket them by tokens generated, compute a weighted acceptance "
    "per bucket, emit JSON, and expose a CLI with argparse. Follow the style of the existing "
    "harness. Output the complete file, no commentary.")

PROSE_TASK = ("Here is the current benchmarking codebase:\n" + CTX +
    "\n\nWrite a clear, flowing prose explanation, for a colleague who does not know this stack, "
    "of what speculative decoding is, why an MTP head helps, and what acceptance rate means in "
    "practice. No code, no bullet points, no headings. About 700 words.")

def logpos():
    return subprocess.run(["docker","logs","llamacpp-bench"],capture_output=True,text=True,
                          errors="ignore").stderr.count("\n") + \
           subprocess.run(["docker","logs","llamacpp-bench"],capture_output=True,text=True,
                          errors="ignore").stdout.count("\n")

def tail_log(n=400):
    r = subprocess.run(["docker","logs","--tail",str(n),"llamacpp-bench"],
                       capture_output=True,text=True,errors="ignore")
    return r.stdout + r.stderr

def run(label, prompt, temp, top_p, max_tokens=800):
    body = json.dumps({
        "model": MODEL,
        "messages":[{"role":"user","content":prompt}],
        "max_tokens": max_tokens, "temperature": temp, "top_p": top_p,
        "top_k": 20, "seed": 1234, "stream": False,
    }).encode()
    req = urllib.request.Request(URL+"/v1/chat/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    t0=time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d=json.load(r)
    wall=time.time()-t0
    u=d.get("usage",{})
    tim=d.get("timings",{})
    log=tail_log(200)
    acc=re.findall(r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", log)
    a = acc[-1] if acc else ("nan","0","0","nan")
    return {
        "label":label,"temp":temp,"top_p":top_p,
        "completion_tokens":u.get("completion_tokens"),
        "prompt_tokens":u.get("prompt_tokens"),
        "decode_tps":round(tim.get("predicted_per_second",float("nan")),2),
        "prefill_tps":round(tim.get("prompt_per_second",float("nan")),2),
        "acceptance":float(a[0]),"accepted":int(a[1]),"drafted":int(a[2]),"mean_len":float(a[3]),
        "wall_s":round(wall,1),
    }

if __name__=="__main__":
    tag=sys.argv[1] if len(sys.argv)>1 else "run"
    print(f"context ~{len(CTX)} chars", flush=True)
    out=[]
    grid=[("code","chat-sampling",CODE_TASK,1.0,0.95),
          ("code","code-sampling",CODE_TASK,0.2,0.90),
          ("prose","chat-sampling",PROSE_TASK,1.0,0.95),
          ("prose","code-sampling",PROSE_TASK,0.2,0.90)]
    if os.environ.get("PROBE_ONLY")=="code_code":
        grid=[g for g in grid if g[0]=="code" and g[1]=="code-sampling"]
    for wl,samp,p,t,tp in grid:
        # warm the prefix so decode is measured clean
        run(f"{wl}/{samp}/warm", p, t, tp, max_tokens=8)
        r=run(f"{wl}/{samp}", p, t, tp)
        r["workload"]=wl; r["sampling"]=samp
        out.append(r)
        print(f"{wl:6s} {samp:14s} temp={t:<4} decode={r['decode_tps']:>6} tok/s  "
              f"acc={r['acceptance']:.3f}  mean_len={r['mean_len']:.2f}  "
              f"({r['accepted']}/{r['drafted']})  n_out={r['completion_tokens']}", flush=True)
    path=f"/data/llm/benchmarks/nemotron-cascade-3-20261224/{tag}.probe.json"
    json.dump(out,open(path,"w"),indent=2)
    print("wrote",path)
