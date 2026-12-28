#!/usr/bin/env python3
"""Reasoning probe: 10 short questions with known answers, thinking on, NVIDIA's sampling (t1.0/p0.95). Tokens and seconds per answer; n is far too small for an accuracy claim."""
import json, re, sys, time, urllib.request
Q = [("What is the remainder when 7^2026 is divided by 100?", "49"),
     ("How many positive divisors does 5040 have?", "60"),
     ("A fair die is rolled three times. How many of the 216 outcomes have a sum of 10?", "27"),
     ("What is the sum of all primes less than 50?", "328"),
     ("How many trailing zeros does 125! have?", "31"),
     ("How many ways can 8 people be split into two unlabeled teams of 4?", "35"),
     ("Find the smallest positive integer n such that n is 2 mod 3, 3 mod 5 and 2 mod 7.", "23"),
     ("What does this Python print? print(sum(i*i for i in range(1, 21) if i % 3 == 0))", "819"),
     ("How many integers from 1 to 1000 inclusive are divisible by 6 or 8 but not by both?", "209"),
     ("A triangle has sides 13, 14 and 15. What is its area?", "84")]
# 209: floor(1000/6)=166, floor(1000/8)=125, lcm 24 -> 41; 166+125-2*41
assert 166 + 125 - 2 * 41 == 209 and pow(7, 2026, 100) == 49 and sum(i*i for i in range(1, 21) if i % 3 == 0) == 819
rows = []
for q, a in Q:
    body = {"messages": [{"role": "user", "content": q + " End with 'Answer: <number>'."}], "max_tokens": 6000, "temperature": 1.0,
            "top_p": 0.95, "top_k": 0, "min_p": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": True}}
    r = urllib.request.Request("http://localhost:8020/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time(); d = json.load(urllib.request.urlopen(r, timeout=600)); m = d["choices"][0]["message"]
    got = re.findall(r"Answer:\W*(-?\d+)", (m.get("content") or "").replace(",", ""))
    rows.append({"q": q, "want": a, "got": got[-1] if got else None, "ok": bool(got) and got[-1] == a, "tokens": d["usage"]["completion_tokens"],
                 "s": round(time.time() - t, 1), "finish": d["choices"][0]["finish_reason"], "thought": len(m.get("reasoning_content") or "")})
    print(rows[-1]["ok"], rows[-1]["tokens"], rows[-1]["s"], rows[-1]["finish"], rows[-1]["thought"], got[-1:], flush=True)
s = {"correct": sum(x["ok"] for x in rows), "n": len(rows), "tokens": sum(x["tokens"] for x in rows), "s": round(sum(x["s"] for x in rows), 1)}
print(s); json.dump({"summary": s, "rows": rows}, open(sys.argv[1], "w"), indent=1)
