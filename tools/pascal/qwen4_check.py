#!/usr/bin/env python3
"""Functional check of one llama-server configuration with Qwen4 on the two GTX 1070 box.

  python3 -I tools/pascal/qwen4_check.py --label NAME --flags "<server flags>" [--tests chat,probe:4000,needle:20000,par:2]
        [--bin DIR] [--gpus 0] [--env K=V ...]

Tests (run in the order given, one server for all):
  chat        three short chat questions with a checkable answer (thinking off)
  probe:N     a document prompt of about N tokens, 24 greedy tokens with top-5 logprobs (compare two runs with --compare A B)
  deep:N      the code word question at about N tokens, then a 200-token follow-up (decode speed at depth)
  follow:N    the same history, then four turns that each add 2k to 12k tokens of new text
  needle:N    a code word hidden in a prompt of about N tokens; the answer must contain it
  needles:N   three code words at 5%, 50% and 90% of a prompt of about N tokens; the answer must list all three (and not a word that was never stated)
  image:N     a code word in a history of about N tokens, then an image question that needs the history too, then two images in one request
  par:K       K needle prompts of --par-tokens tokens sent at once, each with its own code word
  turns:K     K conversations of four turns at once (first prompt of --par-tokens tokens): add a document, ask again, then edit the last
              question (a rollback). Answers must be right and every later turn must reuse the cache
  agent:K     K long agent-like sessions at once, thinking on: tool-output-sized turns until --agent-depth tokens or --agent-minutes.
              Every sixth turn asks for all code words given so far; a turn that reprocesses more than the last exchange is counted
  small:K     K histories (one per instance): short turns of --small-sizes new tokens, first one session alone, then all at once, at each
              depth of --small-depths. Each turn also re-reads a ~100-token reply (as after a thinking block) and decodes 64 tokens.
              After each depth every session must give the code word of its first document (the answer is started for it)
Writes build/pascal/qwen4/NAME/{results.json,server.log}. Exit status 1 when a check fails or the log has an error line.
"""
import argparse, base64, json, os, re, shlex, signal, subprocess, sys, threading, time, urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "build/pascal/qwen4")
MODEL = os.path.expanduser("~/models/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")
# pinned commit: the prompts stay the same when the documents are edited
TEXT_REV = "805661ec"
TEXT_SRC = ["docs/plans/generic-prefill-layer-residency-archive.md", "docs/currentstate.md", "docs/plans/generic-prefill-layer-residency-plan.md", "docs/plans/gtx1070-moe-mtp-optimization.md"]
CODES = ["ZEBRA-4821", "ORCHID-4958", "GRANITE-5095", "FALCON-5232", "MARBLE-5369", "WILLOW-5506"]
CHATS = [("What is 17 * 23? Reply with the number only.", r"391"),
         ("What is the capital of Australia? Reply with the city name only.", r"Canberra"),
         ("Write a Python expression that reverses the string s. Reply with the expression only.", r"s\[::-1\]")]
ERRORS = re.compile(r"GGML_ASSERT|CUDA error|out of memory|illegal memory|Segmentation|terminate called|\bE\s+(srv|llama|ggml|hybrid|lm-prefill)\b")


def compare(a, b):
    ra, rb = (json.load(open(os.path.join(OUT, x, "results.json")))["results"] for x in (a, b))
    pa, pb = ([r for r in rs if r["test"].startswith("probe")] for rs in (ra, rb))
    for x, y in zip(pa, pb):
        la, lb = dict(x["logprobs"][0]), dict(y["logprobs"][0])
        worst = max((abs(la[k] - lb[k]) for k in la if k in lb), default=float("nan"))
        same = next((i for i, (s, t) in enumerate(zip(x["tokens"], y["tokens"])) if s != t), None)
        print(f"{x['test']:14s} {a} vs {b}: top-1 {'same' if x['logprobs'][0][0][0] == y['logprobs'][0][0][0] else 'DIFFERS'}, first-token max diff {worst:.4f} nats, "
              f"{'all ' + str(len(x['tokens'])) + ' tokens equal' if same is None else 'tokens differ from ' + str(same)}, bit-identical {x['logprobs'] == y['logprobs']}")


ap = argparse.ArgumentParser()
ap.add_argument("--label")
ap.add_argument("--flags", default="")
ap.add_argument("--tests", default="chat,probe:2000,needle:6000")
ap.add_argument("--bin", default=os.path.join(REPO, "build/llama-qwen4/bin"))
ap.add_argument("--model", default=MODEL)
ap.add_argument("--gpus", default="0")
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--par-tokens", type=int, default=6000)
ap.add_argument("--agent-depth", type=int, default=235000)
ap.add_argument("--agent-minutes", type=float, default=60)
ap.add_argument("--small-depths", default="20000,150000")
ap.add_argument("--small-sizes", default="150,350,600,850,1100")
ap.add_argument("--port", type=int, default=8197)
ap.add_argument("--timeout", type=int, default=3600)
ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
a = ap.parse_args()
if a.compare:
    compare(*a.compare)
    sys.exit(0)

out = os.path.join(OUT, a.label)
os.makedirs(out, exist_ok=True)
URL = f"http://127.0.0.1:{a.port}"


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        return json.loads(r.read())


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()


if smi("compute-apps=pid"):
    sys.exit("GPU busy, refusing")
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.gpus, LD_LIBRARY_PATH=os.path.abspath(a.bin), LLAMA_LM_LOG="1")
for kv in a.env:
    k, v = kv.split("=", 1)
    env[k] = v
cmd = [os.path.join(a.bin, "llama-server"), "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port)] + shlex.split(a.flags)
log_path = os.path.join(out, "server.log")
log = open(log_path, "w")
srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
peak = {"gpu_mib": [0, 0], "rss_gib": 0.0, "anon_gib": 0.0, "avail_min_gib": 1e9}
stop = threading.Event()


def poll():
    while not stop.is_set():
        try:
            for i, v in enumerate(smi("gpu=memory.used")[:2]):
                peak["gpu_mib"][i] = max(peak["gpu_mib"][i], int(v))
            st = dict(l.split(":", 1) for l in open(f"/proc/{srv.pid}/status") if ":" in l)
            peak["rss_gib"] = max(peak["rss_gib"], int(st["VmRSS"].split()[0]) / 2**20)
            peak["anon_gib"] = max(peak["anon_gib"], int(st["RssAnon"].split()[0]) / 2**20)
            mem = dict(l.split(":", 1) for l in open("/proc/meminfo"))
            peak["avail_min_gib"] = min(peak["avail_min_gib"], int(mem["MemAvailable"].split()[0]) / 2**20)
        except Exception:
            pass
        stop.wait(0.5)


results, failures = [], []


def finish():
    stop.set()
    if srv.poll() is None:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
            failures.append("server did not exit on SIGINT")
    log.close()
    text = open(log_path, errors="replace").read()
    errors = [l.strip()[:200] for l in text.splitlines() if ERRORS.search(l)]
    passes = len(re.findall(r"lm-prefill: pass \d+:", text))
    retries = len(re.findall(r"lm-prefill: trying chunks of", text))     # a pass that was tried again smaller
    if errors:
        failures.append(f"{len(errors)} error lines in the log, first: {errors[0]}")
    json.dump({"cmd": cmd, "env": a.env, "gpus": a.gpus, "results": results, "peak": peak, "passes": passes, "retries": retries, "failures": failures},
              open(os.path.join(out, "results.json"), "w"), indent=1)
    print(f"peak GPU MiB {peak['gpu_mib']}, server RSS {peak['rss_gib']:.1f} GiB (private {peak['anon_gib']:.1f}), lowest free RAM {peak['avail_min_gib']:.1f} GiB; "
          f"layer-major passes {passes}, retried smaller {retries}")
    print("RESULT:", "OK" if not failures else "FAIL: " + "; ".join(failures))
    sys.exit(1 if failures else 0)




def on_term(*_):
    failures.append("killed by a time limit")
    finish()


signal.signal(signal.SIGTERM, on_term)
threading.Thread(target=poll, daemon=True).start()
t0 = time.time()
while True:
    if srv.poll() is not None:
        failures.append(f"server exited with status {srv.returncode} while loading")
        finish()
    try:
        with urllib.request.urlopen(URL + "/health", timeout=2) as r:
            if json.loads(r.read()).get("status") == "ok":
                break
    except Exception:
        pass
    if time.time() - t0 > 900:
        failures.append("server did not become healthy in 900 s")
        finish()
    time.sleep(1)
print(f"loaded in {time.time() - t0:.0f} s", flush=True)

PARTS = [subprocess.run(["git", "-C", REPO, "show", f"{TEXT_REV}:{p}"], capture_output=True, text=True, check=True).stdout for p in TEXT_SRC]
DOC = "".join(PARTS)
CHARS_PER_TOKEN = len(PARTS[0]) / len(post("/tokenize", {"content": PARTS[0]})["tokens"])


def doc(n_tokens, offset=0):
    n = int(n_tokens * CHARS_PER_TOKEN)
    start = int(offset * CHARS_PER_TOKEN) % max(1, len(DOC) - n)
    return DOC[start:start + n]


def timing(r):
    t = r.get("timings", {})
    return {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "pp_tps": round(t.get("prompt_per_second") or 0, 1), "tg_n": t.get("predicted_n"), "tg_tps": round(t.get("predicted_per_second") or 0, 2)}


def chat(content, max_tokens):
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    return r, r["choices"][0]["message"].get("content") or ""


def ask(messages):
    r = post("/v1/chat/completions", {"messages": messages, "max_tokens": 48, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    return r, r["choices"][0]["message"].get("content") or ""


def conversation(k, out_rows):
    first, second = CODES[2*k % len(CODES)], CODES[(2*k + 1) % len(CODES)]
    msgs = [{"role": "user", "content": needle_prompt(a.par_tokens, k + 1, first)[0]}]
    r, text = ask(msgs)
    out_rows.append((1, [first], text, r))
    msgs += [{"role": "assistant", "content": text},
             {"role": "user", "content": doc(1500, offset=50000 + k * 7000) + f"\n\nIMPORTANT NOTE: the second code word is {second}.\n\nName both code words you were told, in order. Reply with the two code words only."}]
    r, text = ask(msgs)
    out_rows.append((2, [first, second], text, r))
    msgs += [{"role": "assistant", "content": text}]
    r, text = ask(msgs + [{"role": "user", "content": "Which of the two code words was told first? Reply with that code word only."}])
    out_rows.append((3, [first], text, r))
    r, text = ask(msgs + [{"role": "user", "content": "Which of the two code words was told second? Reply with that code word only."}])
    out_rows.append((4, [second], text, r))


SIZES = [4000, 600, 9000, 1500, 250, 16000, 3000, 900, 7000, 12000, 400, 5000]
ANIMALS = ["KESTREL", "OTTER", "BADGER", "HERON", "LYNX", "MARTEN", "PLOVER", "STOAT", "IBIS", "GECKO", "TAPIR", "OKAPI"]


def agent(k, rows):
    msgs = [{"role": "system", "content": "You are a coding agent. After each tool output reply with one short sentence about it."}]
    codes, total, turn, t_end = [], 0, 0, time.time() + a.agent_minutes * 60
    while total < a.agent_depth and time.time() < t_end:
        turn += 1
        recall = turn % 6 == 0
        size = SIZES[(turn + 3 * k) % len(SIZES)]
        size = min(size, max(250, a.agent_depth - total))
        body = "Tool output:\n" + doc(size, offset=k * 60000 + total)
        if turn % 3 == 1:
            codes.append(f"{ANIMALS[(len(codes) + 5 * k) % len(ANIMALS)]}-{1000 + 37 * turn + k}")
            body += f"\n\nIMPORTANT NOTE: keep this code word: {codes[-1]}."
        if recall:
            body += "\n\nNow list every code word you were told to keep, from the first to the last, and nothing else."
        msgs.append({"role": "user", "content": body})
        s = time.time()
        r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 3000 if recall else 700, "temperature": 0})
        wall = time.time() - s
        m, finish_reason = r["choices"][0]["message"], r["choices"][0].get("finish_reason")
        text = m.get("content") or ""
        msgs.append({"role": "assistant", "content": text})
        t = timing(r)
        reprocessed = max(0, total - (t["cache_n"] or 0))
        total = (t["cache_n"] or 0) + (t["prompt_n"] or 0) + (t["tg_n"] or 0)
        missing = [c for c in codes if c not in text] if recall and finish_reason != "length" else []
        rows.append({"turn": turn, "depth": total, "wall_s": round(wall, 1), "reprocessed": reprocessed, "recall": recall, "missing": missing, "finish": finish_reason, **t})
        print(f"agent[{k}] turn {turn:3d} depth {total:7d} new {t['prompt_n']:6d} redo {reprocessed:6d} pp {t['pp_tps']:6.1f} gen {t['tg_n']:4d} at {t['tg_tps']:5.2f}"
              f" wall {wall:6.1f} s{' recall ' + ('ok' if not missing else 'MISSING ' + str(missing)) if recall and finish_reason != 'length' else ''}"
              f"{' (cut at max_tokens)' if finish_reason == 'length' else ''}", flush=True)
        time.sleep(2)


def small_turn(k, msgs, code, size, offset, max_tokens=64):
    # the reply is not what the server generated, so it is read again, from the checkpoint at the end of the last prompt
    msgs.append({"role": "assistant", "content": "I looked at that. " + doc(90, offset=offset + 3000)})
    msgs.append({"role": "user", "content": "Tool output:\n" + doc(max(20, size - 30), offset=offset) + "\n\nWhat is the vault code word from the first document? Reply with the code word only."})
    s = time.time()
    r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})
    wall = time.time() - s
    text = r["choices"][0]["message"].get("content") or ""
    t = r.get("timings", {})
    # "answered" is information only: the model often copies the fixed replies above ("I looked at that. ...") instead, also from an empty cache
    return {"i": k, "size": size, "answered": code in text, "answer": text[:60], "wall_s": round(wall, 2), "prompt_ms": round(t.get("prompt_ms") or 0), "tg_ms": round(t.get("predicted_ms") or 0), **timing(r)}


def small(n_sessions):
    sizes = [int(x) for x in a.small_sizes.split(",")]
    depths = [int(x) for x in a.small_depths.split(",")]
    hist = [([], CODES[k % len(CODES)]) for k in range(n_sessions)]
    have, turn = 0, [0] * n_sessions

    def together(fn, ks):
        threads = [threading.Thread(target=fn, args=(k,)) for k in ks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def one(k, size, phase, mode):
        msgs, code = hist[k]
        turn[k] += 1
        row = small_turn(k, msgs, code, size, offset=300000 + 90000 * k + 5000 * turn[k])
        results.append({"test": "small", "depth": phase, "mode": mode, **row})
        print(f"small[{k}] depth {phase:6d} {mode:5s} size {size:5d} new {row['prompt_n']:5d} cached {row['cache_n']:6d} "
              f"prompt {row['prompt_ms'] / 1000:5.1f} s, 64 tokens {row['tg_ms'] / 1000:4.1f} s, turn {row['wall_s']:5.1f} s", flush=True)

    for depth in depths:
        def grow(k):
            msgs, code = hist[k]
            if not msgs:
                msgs.append({"role": "user", "content": needle_prompt(depth, k, code)[0]})
            else:
                msgs.append({"role": "user", "content": "Here is another file:\n\n" + doc(depth - have, offset=120000 + 150000 * k) + "\n\nWhat is the vault code word from the first document? Reply with the code word only."})
            r, text = ask(msgs)
            msgs.append({"role": "assistant", "content": text})
            msgs.append({"role": "user", "content": "Thanks. Wait for the next tool output."})
            r, text = ask(msgs)

        together(grow, range(n_sessions))
        have = depth
        for size in sizes[:1] + sizes:     # the first one warms up and is marked as such
            time.sleep(3)
            one(0, size, depth, "warm" if turn[0] == 0 or results[-1].get("depth") != depth else "solo")
        for size in sizes:
            time.sleep(3)
            together(lambda k: one(k, size, depth, "pair"), range(n_sessions))
        for k, (msgs, code) in enumerate(hist):     # not part of the history that is kept
            r, text = ask(msgs + [{"role": "assistant", "content": "I looked at that."}, {"role": "user", "content": "What is the vault code word from the first document?"},
                                  {"role": "assistant", "content": "The vault code word from the first document is"}])
            ok = code in text
            results.append({"test": "small-check", "i": k, "depth": depth, "ok": ok, "answer": text[:80], **timing(r)})
            print(f"small[{k}] depth {depth:6d} check {'ok ' if ok else 'BAD'} {text.strip()[:30]!r}  new {results[-1]['prompt_n']}, cached {results[-1]['cache_n']}", flush=True)
            if not ok:
                failures.append(f"small[{k}] depth {depth}: code word {code} missing from {text[:80]!r}")


def needle_prompt(n_tokens, k, code=None):
    text = doc(n_tokens, offset=k * 9000)
    cut = text.find("\n", int(len(text) * (0.2 + 0.1 * (k % 5))))
    code = code or CODES[k % len(CODES)]
    body = text[:cut] + f"\n\nIMPORTANT NOTE: the vault code word is {code}. Remember it.\n\n" + text[cut:]
    return body + "\n\nQuestion: what is the vault code word stated in the document above? Reply with the code word only.", code


def needles_prompt(n_tokens):
    text = doc(n_tokens)
    names = ("ALPHA", "BRAVO", "CHARLIE")
    cuts = [text.find("\n", int(len(text) * f)) for f in (0.05, 0.5, 0.9)]
    for name, code, cut in reversed(list(zip(names, CODES, cuts))):
        text = text[:cut] + f"\n\nIMPORTANT NOTE: the {name} vault code word is {code}. Remember it.\n\n" + text[cut:]
    return text + "\n\nQuestion: what are the ALPHA, BRAVO and CHARLIE vault code words stated in the document above? Reply with the three code words only.", list(CODES[:3])


def image_part():
    data = open(os.path.join(REPO, "third_party/llama.cpp/tools/mtmd/test-1.jpeg"), "rb").read()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}}


try:
    for test in a.tests.split(","):
        name, _, arg = test.partition(":")
        if name == "chat":
            for q, expect in CHATS:
                r, text = chat(q, 48)
                ok = re.search(expect, text) is not None
                results.append({"test": "chat", "question": q, "answer": text, "ok": ok, **timing(r)})
                print(f"chat    {'ok ' if ok else 'BAD'} {text.strip()[:60]!r}  tg {results[-1]['tg_tps']} t/s", flush=True)
                if not ok:
                    failures.append(f"chat answer wrong: {text[:80]!r}")
        elif name == "probe":
            r = post("/completion", {"prompt": doc(int(arg)), "n_predict": 24, "temperature": 0, "n_probs": 5, "cache_prompt": False})
            probs = r.get("completion_probabilities", [])
            lp = [[(c.get("token"), c.get("logprob")) for c in p.get("top_logprobs", [])] for p in probs]
            results.append({"test": test, "tokens": [p.get("token") for p in probs], "logprobs": lp, "text": r.get("content"), **timing(r)})
            print(f"{test:13s} {results[-1]['prompt_n']} tokens, prefill {results[-1]['pp_tps']} t/s, tg {results[-1]['tg_tps']} t/s, text {r.get('content', '')[:70]!r}", flush=True)
            if not probs:
                failures.append("probe returned no probabilities")
        elif name == "needle":
            prompt, code = needle_prompt(int(arg), 0)
            r, text = chat(prompt, 32)
            ok = code in text
            results.append({"test": test, "code": code, "answer": text, "ok": ok, **timing(r)})
            print(f"{test:13s} {'ok ' if ok else 'BAD'} {text.strip()[:40]!r}  {results[-1]['prompt_n']} tokens, prefill {results[-1]['pp_tps']} t/s, tg {results[-1]['tg_tps']} t/s", flush=True)
            if not ok:
                failures.append(f"{test}: code word {code} missing from {text[:80]!r}")
        elif name == "needles":
            prompt, codes = needles_prompt(int(arg))
            r, text = chat(prompt, 64)
            missing = [c for c in codes if c not in text]
            control = CODES[3] in text     # never stated: finding it would mean the check cannot fail
            ok = not missing and not control
            results.append({"test": test, "codes": codes, "answer": text, "ok": ok, **timing(r)})
            print(f"{test:13s} {'ok ' if ok else 'BAD'} {3 - len(missing)}/3 {text.strip()[:60]!r}  {results[-1]['prompt_n']} tokens, prefill {results[-1]['pp_tps']} t/s, tg {results[-1]['tg_tps']} t/s", flush=True)
            if not ok:
                failures.append(f"{test}: missing {missing}, control word present {control}: {text[:120]!r}")
        elif name == "image":
            prompt, code = needle_prompt(int(arg), 0)
            msgs = [{"role": "user", "content": prompt}]
            steps = [("history", None, code, 48),
                     ("one image", [image_part(), {"type": "text", "text": "What is the main headline of this newspaper, and what is the vault code word from the document above?"}], None, 96),
                     ("two images", [image_part(), image_part(), {"type": "text", "text": "In which year were these two newspaper pages printed? Reply with the year only."}], "1969", 24),
                     ("text after", "Repeat the vault code word from the document above, nothing else.", code, 48)]
            for step, content, expect, n_max in steps:
                if content is not None:
                    msgs.append({"role": "user", "content": content})
                t0 = time.time()
                r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": n_max, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
                text = r["choices"][0]["message"].get("content") or ""
                ok = (expect in text) if expect else (code in text and "walk on moon" in text.lower())
                results.append({"test": test, "step": step, "answer": text, "ok": ok, "seconds": round(time.time() - t0, 1), **timing(r)})
                x = results[-1]
                print(f"{test:13s} {step:10s} {'ok ' if ok else 'BAD'} {x['seconds']:6.1f} s  {x['prompt_n']} new, {x['cache_n']} cached  {text.strip()[:60]!r}", flush=True)
                if not ok:
                    failures.append(f"{test}/{step}: {text[:120]!r}")
                msgs.append({"role": "assistant", "content": text})
        elif name == "follow":      # tool-output sized turns on top of a deep history
            prompt, code = needle_prompt(int(arg), 0)
            msgs = [{"role": "user", "content": prompt}]
            for i, size in enumerate((0, 2000, 5000, 12000, 3000)):
                if size:
                    msgs.append({"role": "user", "content": "Here is another file:\n\n" + doc(size, offset=250000 + 20000 * i) + "\n\nWhat is the vault code word from the first document? Reply with the code word only."})
                r, text = ask(msgs)
                ok = code in text
                results.append({"test": test, "new_text": size, "code": code, "answer": text, "ok": ok, **timing(r)})
                t = results[-1]
                print(f"{test:13s} {'ok ' if ok else 'BAD'} {text.strip()[:30]!r}  {t['prompt_n']} new, {t['cache_n']} cached, prefill {t['pp_tps']} t/s, {t['prompt_n'] / max(t['pp_tps'], 1e-9):.0f} s", flush=True)
                if not ok:
                    failures.append(f"{test}: code word {code} missing from {text[:80]!r}")
                msgs.append({"role": "assistant", "content": text})
        elif name == "deep":
            prompt, code = needle_prompt(int(arg), 0)
            msgs = [{"role": "user", "content": prompt}]
            r, text = ask(msgs)
            ok = code in text
            results.append({"test": test, "code": code, "answer": text, "ok": ok, **timing(r)})
            print(f"{test:13s} {'ok ' if ok else 'BAD'} {text.strip()[:40]!r}  {results[-1]['prompt_n']} tokens, prefill {results[-1]['pp_tps']} t/s", flush=True)
            if not ok:
                failures.append(f"{test}: code word {code} missing from {text[:80]!r}")
            msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Now summarize the main points of that document in about 200 words."}]
            r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
            more = r["choices"][0]["message"].get("content") or ""
            results.append({"test": test + "-more", "answer": more, **timing(r)})
            print(f"{test:13s} then {results[-1]['tg_n']} tokens at {results[-1]['tg_tps']} t/s ({results[-1]['prompt_n']} new, {results[-1]['cache_n']} cached) {more.strip()[:60]!r}", flush=True)
        elif name == "par":
            k_n = int(arg)
            prompts = [needle_prompt(a.par_tokens, k + 1) for k in range(k_n)]
            ans = [None] * k_n

            def one(i):
                try:
                    ans[i] = chat(prompts[i][0], 32)
                except Exception as e:
                    ans[i] = ({}, f"ERROR {e!r}")

            threads = [threading.Thread(target=one, args=(i,)) for i in range(k_n)]
            s = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.time() - s
            for i, (r, text) in enumerate(ans):
                ok = prompts[i][1] in text
                results.append({"test": test, "i": i, "code": prompts[i][1], "answer": text, "ok": ok, "wall_s": round(wall, 2), **timing(r)})
                print(f"{test}[{i}]        {'ok ' if ok else 'BAD'} {text.strip()[:40]!r}  {results[-1]['prompt_n']} tokens, prefill {results[-1]['pp_tps']} t/s, wall {wall:.1f} s", flush=True)
                if not ok:
                    failures.append(f"{test}[{i}]: code word {prompts[i][1]} missing from {text[:80]!r}")
        elif name == "turns":
            rows = [[] for _ in range(int(arg))]
            errs = []

            def run_conv(i):
                try:
                    conversation(i, rows[i])
                except Exception as e:
                    errs.append(f"{test}[{i}]: {e!r}")

            threads = [threading.Thread(target=run_conv, args=(i,)) for i in range(int(arg))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            failures.extend(errs)
            for i, conv in enumerate(rows):
                for turn, codes, text, r in conv:
                    ok = all(c in text for c in codes)
                    results.append({"test": test, "i": i, "turn": turn, "codes": codes, "answer": text, "ok": ok, **timing(r)})
                    row = results[-1]
                    print(f"{test}[{i}] turn {turn} {'ok ' if ok else 'BAD'} {text.strip()[:40]!r}  new {row['prompt_n']}, cached {row['cache_n']}", flush=True)
                    if not ok:
                        failures.append(f"{test}[{i}] turn {turn}: expected {codes}, got {text[:80]!r}")
                    if turn > 1 and not row["cache_n"]:
                        failures.append(f"{test}[{i}] turn {turn}: no cache reuse")
        elif name == "agent":
            rows = [[] for _ in range(int(arg))]

            def run_agent(i):
                try:
                    agent(i, rows[i])
                except Exception as e:
                    detail = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                    failures.append(f"agent[{i}] turn {len(rows[i]) + 1}: {e!r} {detail}")
                    print(failures[-1], flush=True)

            threads = [threading.Thread(target=run_agent, args=(i,)) for i in range(int(arg))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for i, conv in enumerate(rows):
                results.extend({"test": test, "i": i, **row} for row in conv)
                bad = [row["turn"] for row in conv if row["missing"]]
                if bad:
                    failures.append(f"agent[{i}]: code words missing at turns {bad}")
        elif name == "small":
            small(int(arg))
        else:
            failures.append(f"unknown test {test}")
except Exception as e:
    failures.append(f"request failed: {e!r}")
finish()
