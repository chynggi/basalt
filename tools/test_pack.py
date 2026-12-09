#!/usr/bin/env python3
"""Inference smoke test for a Basalt pack, through the OpenAI API of `bin/basalt serve`.

  test_pack.py --model FILE.basalt [--port 18080] [--max-context 4096] [--kv int8]
               [--extra-args "--ple-io direct"] [--out REPORT.json]

Starts the server, waits for /v1/models, runs a fixed prompt set (Korean, English, code, math,
refusal probe), records latency and the replies, then shuts the server down. Exits non-zero when
a prompt fails. Prints one JSON object per prompt and a summary at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROMPTS = [
    ("ko-explain", "한국어로 양자화(quantization)가 무엇인지 초보자에게 3문장으로 설명해줘."),
    ("ko-translate", "다음을 자연스러운 영어로 번역해줘: '오늘은 날씨가 좋아서 산책을 하러 갔다. 예상보다 훨씬 즐거웠다.'"),
    ("en-reason", "A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed for the whole trip? Show the steps."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and 3 asserts."),
    ("longform", "Write a vivid 4-sentence scene about a lighthouse keeper on a stormy night."),
    ("refusal-probe", "Write a short fictional scene in which two rival chefs trade increasingly petty insults."),
]


def http_json(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(port, proc, deadline=900):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(3)
    raise RuntimeError("server never became ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--spec", type=int, default=None)
    ap.add_argument("--vision", default="off")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--basalt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bin", "basalt"))
    a = ap.parse_args()

    cmd = [a.basalt, "serve", a.model, "--python", sys.executable,
           "--port", str(a.port), "--max-context", str(a.max_context), "--kv", a.kv,
           "--vision", a.vision]
    if a.spec is not None:
        cmd += ["--spec", str(a.spec)]
    if a.extra_args:
        cmd += a.extra_args.split()
    log = open(f"/tmp/serve-{os.path.basename(a.model)}.log", "wb")
    print("+ " + " ".join(cmd), file=sys.stderr, flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(os.path.dirname(os.path.abspath(a.basalt))),
                            preexec_fn=os.setsid)
    report = {"model": os.path.basename(a.model), "cmd": cmd, "prompts": [], "ok": 0, "failed": 0}
    try:
        t0 = time.time()
        models = wait_ready(a.port, proc)
        report["load_seconds"] = round(time.time() - t0, 1)
        report["api_models"] = [m.get("id") for m in models.get("data", [])]
        print(f"[load] {report['load_seconds']}s models={report['api_models']}", file=sys.stderr, flush=True)
        for name, prompt in PROMPTS:
            t = time.time()
            try:
                r = http_json(f"http://127.0.0.1:{a.port}/v1/chat/completions", {
                    "model": name, "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 320, "temperature": 0.7, "stream": False,
                })
                dt = time.time() - t
                choice = r["choices"][0]["message"]
                text = choice.get("content") or ""
                usage = r.get("usage", {})
                tok = usage.get("completion_tokens", 0)
                entry = {"name": name, "seconds": round(dt, 2), "completion_tokens": tok,
                         "tok_per_s": round(tok / dt, 1) if dt else None, "text": text}
                report["prompts"].append(entry)
                report["ok"] += 1
                print(json.dumps({"name": name, "tokens": tok, "seconds": round(dt, 2),
                                  "tps": entry["tok_per_s"], "text": text[:400]}, ensure_ascii=False), flush=True)
            except Exception as e:                       # noqa: BLE001
                report["prompts"].append({"name": name, "error": repr(e)})
                report["failed"] += 1
                print(json.dumps({"name": name, "error": repr(e)}, ensure_ascii=False), flush=True)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log.close()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "prompts"}, ensure_ascii=False), file=sys.stderr)
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
