#!/usr/bin/env python3
"""Benchmark llama-server and write the results to the chart CSV.

Server:
  - nothing listens on --host/--port: the script starts one from your run-server
    script (run-server.ps1 / run-server.sh in the repository root, or
    --server-script), once per KV type, and stops it afterwards. From that
    command it takes the program, the model and all flags, and changes only:
    host, port, the KV type (--kv), and for a clean prefill in every test
    --ctx-checkpoints 0 --cache-ram 0 --no-cache-prompt and, with --lm-prefill,
    --lm-prefill-prearm always.
  - a server already listens there: it is benchmarked as it is. The script
    warns when its flags are not the clean ones, and asks you to restart it
    when --kv names another KV type.

Each run: one unmeasured warm-up, then every prompt --runs times. The CSV gets
the median of the runs, one row per (engine, model quant, KV type, prompt), in
docs/benchmarks/<model>-runs.csv; other rows are kept. Every single run is kept
in docs/benchmarks/raw/. For Qwen4 the CSV is the input of
tools/perf-charts/qwen4_perf_charts.py.

Prompts: "explain DFS" and four files in tools/perf-charts/prompts/ (a web page
task and three sizes of the Frankenstein text). --prompts-dir or BENCH_PROMPTS_DIR
points at another folder.

Examples (from the repository root):
    python tools/perf-charts/bench_server.py --kv q4,q5,q8
    python tools/perf-charts/bench_server.py --kv q8 --model qwen4:q8k_xl
    python tools/perf-charts/bench_server.py --port 8033          # a server that already runs
    python tools/perf-charts/bench_server.py --host 192.168.1.20 --kv q8
    python tools/perf-charts/bench_server.py --list-models

Starting a server uses the GPU: on a shared machine run it through
tools/with-gpu-lock.ps1. Standard library only.
"""

import argparse
import csv
import datetime
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SETUP_PS1 = os.path.join(ROOT, "setup.ps1")
BENCH_DIR = os.path.join(ROOT, "docs", "benchmarks")
DEFAULT_SERVER_SCRIPT = os.path.join(ROOT, "run-server.ps1" if os.name == "nt" else "run-server.sh")
DEFAULT_PROMPTS_DIR = os.environ.get("BENCH_PROMPTS_DIR") or os.path.join(ROOT, "tools", "perf-charts", "prompts")

# id = name for --prompts; group = chart column; suffix is put after the file text.
SUMMARIZE = "\n\nSummarize in 3 paragraphs."
PROMPTS = [
    dict(id="dfs", group="lt500", text="explain DFS"),
    dict(id="web20k", group="k20", file="WebPageTest 20kcontext.txt"),
    dict(id="quarter", group="k50", file="frankensteinQuarter.txt", suffix=SUMMARIZE),
    dict(id="half", group="k100", file="frankensteinHALF.txt", suffix=SUMMARIZE),
    dict(id="full", group="k200", file="frankenstein.txt", suffix=SUMMARIZE),
]

KV_ALIASES = {"q4": "q4_0", "q5": "q5_0", "q8": "q8_0"}
CHART_KV = "q8_0"  # the charts show this KV type; other types are kept in the CSV

# server flags the script reads or sets: every spelling of each
FLAG_MODEL = ["-m", "--model"]
FLAG_HOST = ["--host"]
FLAG_PORT = ["--port"]
FLAG_CTK = ["-ctk", "--cache-type-k"]
FLAG_CTV = ["-ctv", "--cache-type-v"]
FLAG_CHECKPOINTS = ["--ctx-checkpoints", "-ctxcp", "--swa-checkpoints"]
FLAG_CACHE_RAM = ["--cache-ram", "-cram"]
FLAG_PREARM = ["--lm-prefill-prearm"]
FLAG_CACHE_PROMPT = ["--cache-prompt", "--no-cache-prompt"]  # no value

# ~3,400 tokens of text that no test prompt holds: above the size from which the
# layer-major prefill is used (700 on Qwen4 with --hybrid-moe, 1,024 by default)
WARMUP_TEXT = "".join(f"Line {i}: this text only warms up the server.\n" for i in range(220)) + \
    "Reply with a short sentence."
WARMUP_TOKENS = 64

FIELDS = [
    "run_id", "engine", "quant", "group", "charted",
    "prompt_tokens", "pp_time_s", "pp_tok_s", "gen_tokens", "tg_time_s", "tg_tok_s",
    "total_time_s", "total_tokens", "time_precision", "source_lines", "note",
    "model", "kv", "kv_verified", "clean_flags", "runs", "pp_spread_pct", "tg_spread_pct",
    "build", "date", "prompt_id", "cached_tokens", "draft_tokens", "draft_accepted",
    "finish_reason", "raw_file",
]


class BenchError(Exception):
    pass


# ---------------------------------------------------------------- setup.ps1 list

def load_setup_models():
    """The model table of the setup wizard, in its menu order (number = position)."""
    with open(SETUP_PS1, encoding="utf-8-sig") as handle:
        text = handle.read()
    start = text.index("$script:MODELS = @(")
    block = text[start:text.index("$script:RECIPES", start)]
    models = []
    for entry in block.split("[pscustomobject]@{")[1:]:
        f = dict(re.findall(r"\b(Key|Quant|Label|File|DefaultDir)='([^']*)'", entry))
        if "Key" in f and "File" in f:
            models.append(dict(number=len(models) + 1, key=f["Key"], quant=f.get("Quant", ""),
                               label=f.get("Label", ""), file=f["File"], dir=f.get("DefaultDir", "")))
    if not models:
        raise BenchError(f"could not read the model table from {SETUP_PS1}")
    return models


def base_name(model_file):
    """'Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf' -> 'qwen4-35b-a3b'."""
    stem = re.sub(r"\.gguf$", "", model_file, flags=re.I)
    return re.sub(r"-(UD-)?(I?Q\d|BF16|F16).*$", "", stem, flags=re.I).lower()


def quant_label(model_file):
    """'...-UD-Q8_K_XL-00001-of-00002.gguf' -> 'UD Q8 K XL' (the CSV's spelling)."""
    m = re.search(r"-((?:UD-)?(?:I?Q\d+(?:_[A-Za-z0-9]+)*|BF16|F16))(?:-\d{5}-of-\d{5})?\.gguf$",
                  model_file, flags=re.I)
    return re.sub(r"[-_]", " ", m.group(1)) if m else "unknown"


def file_name(path):
    return re.split(r"[\\/]", path or "")[-1]


def pick_model(spec, models):
    """--model: menu number, 'key' or 'key:quant'. Returns (entry, exact_file)."""
    if spec.isdigit():
        n = int(spec)
        if not 1 <= n <= len(models):
            raise BenchError(f"--model {spec}: numbers go from 1 to {len(models)} (see --list-models)")
        return models[n - 1], True
    key, _, quant = spec.partition(":")
    pool = [m for m in models if m["key"] == key]
    if not pool:
        keys = ", ".join(sorted({m["key"] for m in models}))
        raise BenchError(f"--model {spec}: unknown model (keys: {keys}; see --list-models)")
    if not quant:
        return pool[0], False
    for m in pool:
        if m["quant"] == quant:
            return m, True
    raise BenchError(f"--model {spec}: {key} has {', '.join(m['quant'] for m in pool)}")


def check_model(chosen, exact, model_file):
    if not chosen:
        return
    if exact and model_file.lower() != chosen["file"].lower():
        raise BenchError(f"the server serves {model_file}, --model asks for {chosen['file']}")
    if not exact and base_name(model_file) != base_name(chosen["file"]):
        raise BenchError(f"the server serves {model_file}, not a {chosen['key']} model")


# ---------------------------------------------------------------- server flags

def flag_value(args, names):
    """Last value of a flag in an argument list, or None."""
    value = None
    for i, token in enumerate(args):
        name, sep, inline = token.partition("=")
        if name in names:
            value = inline if sep else (args[i + 1] if i + 1 < len(args) else None)
    return value


def set_flag(args, names, value=None, has_value=True):
    """Remove every spelling of a flag (and its value), then append names[0]."""
    kept, skip = [], False
    for token in args:
        if skip:
            skip = False
            continue
        name, sep, _ = token.partition("=")
        if name in names:
            skip = has_value and not sep
            continue
        kept.append(token)
    if value is not None:
        kept += [names[0], str(value)] if has_value else [value]
    return kept


def kv_of(args):
    ctk = flag_value(args, FLAG_CTK) or "f16"
    ctv = flag_value(args, FLAG_CTV) or "f16"
    return ctk if ctk == ctv else f"{ctk}/{ctv}"


def split_command(command_line):
    return [t.replace('"', "") for t in re.findall(r'(?:[^\s"]|"[^"]*")+', command_line)]


def parse_server_script(path):
    """(exe, args, env) of a run-server script: its variables and its one-line server command."""
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        lines = [line.strip() for line in handle.read().splitlines()]
    powershell = path.lower().endswith(".ps1")
    assign = (r"\$(\w+)" if powershell else r"(\w+)") + r"""\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"']+))$"""
    variables, env, command = {}, {}, None
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if powershell:
            m = re.match(r"""\$env:(\w+)\s*=\s*["']?([^"']*)["']?$""", line)
            if m:
                env[m.group(1)] = m.group(2)
                continue
            if line.startswith("& "):
                command = line[2:]
                continue
        else:
            if line.startswith("export "):
                env.update({k: v.strip('"') for k, v in re.findall(r'(\w+)=("[^"]*"|\S+)', line[7:])})
                continue
            if re.match(r'"?\$\{?EXE\}?"?\s', line):
                command = line
                continue
        m = re.match(assign, line)
        if m:
            variables[m.group(1).lower()] = next(g for g in m.groups()[1:] if g is not None)
    if not command or command.endswith(("\\", "`")):
        raise BenchError(f"{path}: no one-line llama-server command found (the wizard's run-server "
                         "script has one). Start that server yourself and run this script against it.")
    command = re.split(r"\s2>&1|\s\|\s", command)[0]

    def expand(token):
        def value(m):
            name = m.group(1).lower()
            if name not in variables:
                raise BenchError(f"{path}: the command uses ${m.group(1)}, which the script does not set plainly")
            return variables[name]
        return re.sub(r"\$\{?(\w+)\}?", value, token)

    tokens = [expand(t) for t in split_command(command)]
    return tokens[0], tokens[1:], env


def clean_args(args, host, port, kv):
    """The script's server command changed for a benchmark (see the module text)."""
    if kv:
        args = set_flag(set_flag(args, FLAG_CTK, kv), FLAG_CTV, kv)
    args = set_flag(args, FLAG_HOST, "127.0.0.1" if host == "localhost" else host)
    args = set_flag(args, FLAG_PORT, port)
    args = set_flag(args, FLAG_CHECKPOINTS, 0)
    args = set_flag(args, FLAG_CACHE_RAM, 0)
    args = set_flag(args, FLAG_CACHE_PROMPT, "--no-cache-prompt", has_value=False)
    if "--lm-prefill" in args:
        args = set_flag(args, FLAG_PREARM, "always")
    return args


def script_model(args, chosen, exact):
    """--model in start mode: put the chosen quant's file into the script's command."""
    current = flag_value(args, FLAG_MODEL)
    if not current:
        raise BenchError("the run-server script's command has no -m <model>")
    if not chosen:
        return args
    if base_name(file_name(current)) != base_name(chosen["file"]):
        raise BenchError(f"the run-server script serves {file_name(current)}; its flags are for that model. "
                         f"Make a run-server script for {chosen['key']} with the setup wizard and pass it "
                         "with --server-script")
    if not exact or file_name(current).lower() == chosen["file"].lower():
        return args
    folder = os.path.dirname(current)
    candidates = [os.path.join(chosen["dir"], chosen["file"]),
                  os.path.join(folder, chosen["file"]),
                  os.path.join(os.path.dirname(folder), file_name(chosen["dir"]), chosen["file"])]
    for path in candidates:
        if os.path.isfile(path):
            args = set_flag(args, FLAG_MODEL, path)
            mmproj = flag_value(args, ["--mmproj"])
            if mmproj and os.path.isfile(os.path.join(os.path.dirname(path), file_name(mmproj))):
                args = set_flag(args, ["--mmproj"], os.path.join(os.path.dirname(path), file_name(mmproj)))
            return args
    raise BenchError(f"{chosen['file']} is not on this machine (looked in: "
                     f"{', '.join(os.path.dirname(c) for c in candidates)})")


def strip_paths(args):
    """Server flags without folder names, for the raw record."""
    return " ".join(file_name(t) for t in args)


# ---------------------------------------------------------------- local processes

def powershell(script):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    return subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                          capture_output=True, text=True, timeout=60).stdout.strip()


def listener_command_line(port):
    """Command line of the local process that listens on the port, or ''."""
    try:
        if os.name == "nt":
            return powershell(
                f"$c = Get-NetTCPConnection -State Listen -LocalPort {int(port)} -ErrorAction SilentlyContinue "
                "| Select-Object -First 1; if ($c) { (Get-CimInstance Win32_Process "
                "-Filter \"ProcessId=$($c.OwningProcess)\").CommandLine }")
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{int(port)}"], capture_output=True, text=True, timeout=30)
        pid = re.search(r"pid=(\d+)", out.stdout)
        if not pid:
            return ""
        with open(f"/proc/{pid.group(1)}/cmdline", "rb") as handle:
            return " ".join(f'"{a}"' for a in handle.read().decode("utf-8", "replace").split("\0") if a)
    except (OSError, subprocess.SubprocessError, TypeError):
        return ""


def running_llama_servers():
    """['pid 123, port 8033', ...] of llama-server processes on this machine."""
    try:
        if os.name == "nt":
            out = powershell(
                "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | ForEach-Object { "
                "$p = (Get-NetTCPConnection -State Listen -OwningProcess $_.ProcessId -ErrorAction "
                "SilentlyContinue).LocalPort -join ' '; \"pid $($_.ProcessId), port $p\" }")
            return [line for line in out.splitlines() if line.strip()]
        out = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True, timeout=30)
        return [f"pid {pid}" for pid in out.stdout.split()]
    except (OSError, subprocess.SubprocessError, TypeError):
        return []


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------- server access

class Server:
    def __init__(self, host, port, api_key, timeout):
        self.host, self.port, self.timeout = host, port, timeout
        self.connect_host = "127.0.0.1" if host in ("localhost", "0.0.0.0") else host
        shown = f"[{self.connect_host}]" if ":" in self.connect_host else self.connect_host
        self.base = f"http://{shown}:{port}"
        self.api_key = api_key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def is_local(self):
        return self.host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")

    def call(self, path, body=None, timeout=None):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with self.opener.open(request, timeout=timeout or self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace")[:500]
            raise BenchError(f"{path}: HTTP {err.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as err:
            raise BenchError(f"{path}: {getattr(err, 'reason', err)}") from None

    def wait_ready(self, wait_down_s, process=None):
        """Wait for /health. A loading model (503) is waited for up to 15 minutes."""
        started = time.time()
        said = False
        while True:
            if process and process.poll() is not None:
                raise BenchError(f"the server stopped while starting (exit code {process.returncode})")
            try:
                self.call("/health", timeout=10)
                return
            except BenchError as err:
                limit = 900 if "HTTP 503" in str(err) else wait_down_s
                if time.time() - started >= limit:
                    raise BenchError(f"no server ready at {self.base} ({err})") from None
                if not said:
                    print(f"  waiting for the server at {self.base} ...")
                    said = True
                time.sleep(3)


class OwnServer:
    """A llama-server started by this script; its output goes to a file in the temp folder."""

    def __init__(self, server, exe, args, env, tag):
        self.args = args
        self.log = os.path.join(tempfile.gettempdir(), f"bench-server-{server.port}-{tag}.log")
        if not os.path.isfile(exe):
            raise BenchError(f"server program not found: {exe}")
        print(f"  starting the server (log: {self.log})")
        self.handle = open(self.log, "w", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen([exe] + args, stdout=self.handle, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, **env))
        try:
            server.wait_ready(wait_down_s=900, process=self.process)
        except BaseException:
            self.stop()
            with open(self.log, encoding="utf-8", errors="replace") as handle:
                print("  --- end of the server log ---\n  " + "\n  ".join(handle.read().splitlines()[-25:]))
            raise

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            time.sleep(5)  # let the port and the video memory go before a next start
        self.handle.close()


def probe(server, args=None):
    """What the server runs. args: its argument list when known, else read from the listening process."""
    props = server.call("/props", timeout=30)
    model_file = file_name(props.get("model_path"))
    info = dict(
        model_file=model_file,
        n_ctx=int(props.get("default_generation_settings", {}).get("n_ctx") or 0),
        build=props.get("build_info") or "unknown",
        kv=None, clean="unknown", flags="",
    )
    if args is None and server.is_local():
        line = listener_command_line(server.port)
        args = split_command(line)[1:] if line else None
        served = flag_value(args, FLAG_MODEL) if args else None
        if "llama" not in line.lower() or (served and file_name(served) != model_file):
            args = None
    if args is not None:
        info["kv"] = kv_of(args)
        info["clean"] = "yes" if flag_value(args, FLAG_CHECKPOINTS) == "0" else "no"
        info["flags"] = strip_paths(args)
    return info


def ask(question):
    no_terminal = "the server must be restarted for this KV type; run the script in a terminal"
    if not sys.stdin.isatty():
        raise BenchError(no_terminal)
    try:
        return input(question).strip().lower()
    except EOFError:  # Windows reports NUL as a terminal
        raise BenchError(no_terminal) from None


def server_for_kv(server, wanted, several, first):
    """A server the script did not start: probe() of one that runs the wanted KV type, None to skip it."""
    server.wait_ready(wait_down_s=0 if first else 900)
    while True:
        info = probe(server)
        if wanted is None or info["kv"] == wanted:
            return info
        unreadable = info["kv"] is None  # remote server: the user's word is all there is
        if unreadable and not several:
            return info
        current = "a KV type this script cannot read" if unreadable else f"KV {info['kv']}"
        answer = ask(f"\nThe server runs {current}, wanted {wanted}. Restart it if needed (same flags, "
                     f"-ctk {wanted} -ctv {wanted}), then press Enter (s = skip, q = quit): ")
        if answer == "q":
            raise KeyboardInterrupt
        if answer == "s":
            return None
        server.wait_ready(wait_down_s=900)
        if unreadable:
            return probe(server)


# ---------------------------------------------------------------- measuring

def load_prompts(ids, directory):
    by_id = {p["id"]: p for p in PROMPTS}
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        raise BenchError(f"unknown prompt {', '.join(unknown)} (choose {', '.join(by_id)})")
    loaded = []
    for name in ids:
        prompt = dict(by_id[name])
        if "file" in prompt:
            path = os.path.join(directory, prompt["file"])
            if not os.path.isfile(path):
                raise BenchError(f"prompt file not found: {path} (see --prompts-dir)")
            with open(path, encoding="utf-8-sig", errors="replace") as handle:
                text = handle.read()
            if "suffix" in prompt:  # one instruction only: drop the "Summarize ...:" lines the file holds
                text = re.sub(r"(?m)^Summarize\b[^\n]{0,60}:[ \t]*(?:\n|$)", "", text).rstrip() + prompt["suffix"]
            prompt["text"] = text
        loaded.append(prompt)
    return loaded


def complete(server, text, max_tokens, temperature):
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "cache_prompt": False,  # measure the whole prompt every time
        "stream": False,
    }
    done = threading.Event()
    started = time.time()

    def heartbeat():
        while not done.wait(20):
            print(f"      ... {time.time() - started:.0f} s")

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        answer = server.call("/v1/chat/completions", body)
    finally:
        done.set()
    timings = answer.get("timings")
    if not timings:
        raise BenchError("the server's answer has no 'timings' (not a llama-server?)")
    return answer, timings


def summarize(timings):
    """The CSV values of a prompt: the median over its runs of each number the server reported."""
    def med(key):
        return statistics.median(t[key] for t in timings)

    def spread(key):
        return f"{(max(t[key] for t in timings) - min(t[key] for t in timings)) / med(key) * 100:.1f}" \
            if med(key) else ""

    prompt, gen = round(med("prompt_n")), round(med("predicted_n"))
    pp_s, tg_s = med("prompt_ms") / 1000, med("predicted_ms") / 1000
    drafted = [t for t in timings if "draft_n" in t]
    return {
        "prompt_tokens": prompt,
        "pp_time_s": f"{pp_s:.5f}",
        "pp_tok_s": f"{med('prompt_per_second'):.2f}",
        "gen_tokens": gen,
        "tg_time_s": f"{tg_s:.5f}",
        "tg_tok_s": f"{med('predicted_per_second'):.2f}",
        "total_time_s": f"{pp_s + tg_s:.5f}",
        "total_tokens": prompt + gen,
        "runs": len(timings),
        "pp_spread_pct": spread("prompt_per_second"),
        "tg_spread_pct": spread("predicted_per_second"),
        "cached_tokens": max(t.get("cache_n", 0) for t in timings),
        "draft_tokens": drafted[-1]["draft_n"] if drafted else "",
        "draft_accepted": drafted[-1]["draft_n_accepted"] if drafted else "",
    }


def measure(server, prompt, info, args, raw_path, context):
    """Run one prompt --runs times. Returns the CSV values, or raises BenchError."""
    count = len(server.call("/tokenize", {"content": prompt["text"]})["tokens"])
    room = info["n_ctx"] - count - 64  # 64 for the chat template
    if info["n_ctx"] and room < 16:
        raise BenchError(f"prompt has {count:,} tokens, the server's context per slot is {info['n_ctx']:,}")
    max_tokens = min(args.max_tokens, room) if info["n_ctx"] else args.max_tokens

    timings, lines, finishes = [], [], []
    for i in range(args.runs):
        time.sleep(args.pause)  # the server prepares the next pass while idle (--lm-prefill-prearm)
        answer, t = complete(server, prompt["text"], max_tokens, args.temperature)
        choice = (answer.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        record = dict(context, prompt_id=prompt["id"], run=i + 1, max_tokens=max_tokens,
                      finish_reason=choice.get("finish_reason"), timings=t,
                      answer_start=(message.get("content") or message.get("reasoning_content") or "")[:300])
        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
        with open(raw_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        with open(raw_path, encoding="utf-8") as handle:
            lines.append(str(sum(1 for _ in handle)))
        timings.append(t)
        finishes.append(choice.get("finish_reason") or "")
        print(f"    run {i + 1}: prefill {t['prompt_n']:,} tok in {t['prompt_ms'] / 1000:.2f} s "
              f"({t['prompt_per_second']:,.1f} tok/s) | decode {t['predicted_n']:,} tok in "
              f"{t['predicted_ms'] / 1000:.2f} s ({t['predicted_per_second']:,.1f} tok/s)")

    values = summarize(timings)
    values["source_lines"] = ";".join(lines)
    values["finish_reason"] = ";".join(sorted(set(finishes)))
    return values


# ---------------------------------------------------------------- CSV

def same_cell(old, new):
    """The row the new one replaces. Old hand-written rows have no model / kv column (KV q8_0)."""
    return (old["engine"] == new["engine"] and old["quant"] == new["quant"]
            and old["group"] == new["group"]
            and (old.get("kv") or CHART_KV) == new["kv"]
            and (old.get("model") or new["model"]) == new["model"])


def upsert(path, row):
    rows, fields = [], list(FIELDS)
    if os.path.isfile(path):
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields += [f for f in reader.fieldnames or [] if f not in fields]
    hits = [i for i, old in enumerate(rows) if same_cell(old, row)]
    replaced = [rows[i]["run_id"] for i in hits]
    if hits:
        rows[hits[0]] = row
        rows = [r for i, r in enumerate(rows) if i not in hits[1:]]
    else:
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(path + ".tmp", path)
    return replaced


def repo_path(path):
    """Path as stored in the CSV: from the repository root when it is below it."""
    try:
        relative = os.path.relpath(path, ROOT)
    except ValueError:  # another drive
        relative = ".."
    return (path if relative.startswith("..") else relative).replace("\\", "/")


def bench(server, info, kv, args, models, chosen, exact, prompts, results, failures):
    """Warm up and measure every prompt on the server as it runs now."""
    model_file = info["model_file"]
    if not model_file:
        raise BenchError("the server does not report a model path")
    check_model(chosen, exact, model_file)
    known = next((m for m in models if base_name(m["file"]) == base_name(model_file)), None)
    model = known["key"] if known else base_name(model_file)
    quant = quant_label(model_file)
    if not known:
        print(f"  note: {model_file} is not a model of the setup list")
    verified = "yes" if info["kv"] == kv else "no"

    now = datetime.datetime.now()
    csv_path = args.csv or os.path.join(BENCH_DIR, f"{model}-runs.csv")
    raw_path = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "raw",
                            f"{model}-{quant.replace(' ', '_')}-{kv.replace('/', '-')}-{now:%Y%m%d-%H%M%S}.jsonl")
    context = dict(date=now.isoformat(timespec="seconds"), engine=args.engine, model=model,
                   model_file=model_file, quant=quant, kv=kv, build=info["build"],
                   n_ctx=info["n_ctx"], temperature=args.temperature, server_flags=info["flags"])
    print(f"\n{model} {quant} | KV {kv}{'' if verified == 'yes' else ' (not verified)'} | "
          f"context {info['n_ctx']:,} | build {info['build']}")
    if info["clean"] == "no":
        print("  WARNING: this server keeps context checkpoints, so the end of each prompt is a second batch.\n"
              "  For a clean prefill restart it with --ctx-checkpoints 0 --cache-ram 0 --lm-prefill-prearm always,\n"
              "  or stop it and let this script start the server.")

    if not args.no_warmup:
        print(f"  warm-up (not measured): ~3,400 prompt tokens, {WARMUP_TOKENS} generated")
        complete(server, WARMUP_TEXT, WARMUP_TOKENS, args.temperature)

    for prompt in prompts:
        print(f"  {prompt['id']} ({prompt['group']})")
        try:
            values = measure(server, prompt, info, args, raw_path, context)
        except BenchError as err:
            failures.append(f"KV {kv} {prompt['id']}: {err}")
            print(f"    FAILED: {err}")
            continue
        charted = "yes" if kv == CHART_KV else "no"
        note = [args.note] if args.note else []
        if values["cached_tokens"]:
            charted = "no"
            note.append(f"{values['cached_tokens']} prompt tokens came from cache")
            print(f"    warning: {values['cached_tokens']} tokens came from the server's cache; not charted")
        if values["runs"] > 1:
            note.append(f"median of {values['runs']} runs")
        engine_id = "tb" if args.engine == "this build" else args.engine.replace(" ", "_")
        row = dict(values,
                   run_id=f"{engine_id}-{quant.replace('UD ', '').replace(' ', '_')}-{prompt['group']}-{kv}",
                   engine=args.engine, quant=quant, group=prompt["group"], charted=charted,
                   time_precision="api", note="; ".join(note), model=model, kv=kv, kv_verified=verified,
                   clean_flags=info["clean"], build=info["build"], date=context["date"],
                   prompt_id=prompt["id"], raw_file=repo_path(raw_path))
        replaced = upsert(csv_path, row)
        if replaced:
            print(f"    replaced CSV row(s): {', '.join(replaced)}")
        results.append((csv_path, row))


# ---------------------------------------------------------------- main

def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark llama-server and update the chart CSV.")
    parser.add_argument("--host", default="localhost", help="server host (default: localhost)")
    parser.add_argument("--port", type=int, default=8090, help="server port (default: 8090)")
    parser.add_argument("--model", help="model of the setup list: number, key or key:quant "
                                        "(default: what the server or the run-server script has)")
    parser.add_argument("--kv", help="KV cache types, e.g. q8 or q4,q5,q8 (default: the server's own)")
    parser.add_argument("--prompts", default=",".join(p["id"] for p in PROMPTS),
                        help="comma list (default: %(default)s)")
    parser.add_argument("--prompts-dir", default=DEFAULT_PROMPTS_DIR, help="default: %(default)s")
    parser.add_argument("--runs", type=int, default=2, help="runs per prompt, the median is kept (of 2 runs: their mean; default: 2)")
    parser.add_argument("--max-tokens", type=int, default=16000,
                        help="decode limit per answer (default: %(default)s; the model may stop earlier)")
    parser.add_argument("--temperature", type=float, default=0.0, help="default: 0 (greedy, repeatable)")
    parser.add_argument("--pause", type=float, default=3.0, help="idle seconds before each run (default: 3)")
    parser.add_argument("--no-warmup", action="store_true", help="skip the unmeasured first request")
    parser.add_argument("--server-script", help=f"run-server script to start the server from "
                                                f"(default: {os.path.basename(DEFAULT_SERVER_SCRIPT)} in the "
                                                "repository root)")
    parser.add_argument("--no-start", action="store_true", help="never start a server, only use a running one")
    parser.add_argument("--force-start", action="store_true",
                        help="start a server although another llama-server runs on this machine")
    parser.add_argument("--engine", default="this build",
                        help="engine name in the CSV, e.g. 'mainline' for a stock server (default: %(default)s)")
    parser.add_argument("--csv", help="output CSV (default: docs/benchmarks/<model>-runs.csv)")
    parser.add_argument("--note", default="", help="free text stored in every row")
    parser.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY"), help="if the server needs one")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per request (default: %(default)s)")
    parser.add_argument("--list-models", action="store_true", help="print the setup list and exit")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.max_tokens < 1:
        parser.error("--runs and --max-tokens must be at least 1")
    return args


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True, errors="replace")
    args = parse_args(argv)
    models = load_setup_models()
    if args.list_models:
        for m in models:
            print(f"{m['number']:>3}  {m['key'] + ':' + m['quant']:<16} {m['label']}")
        return 0

    chosen, exact = pick_model(args.model, models) if args.model else (None, False)
    prompts = load_prompts([p.strip() for p in args.prompts.split(",") if p.strip()], args.prompts_dir)
    kvs = [KV_ALIASES.get(k.strip().lower(), k.strip().lower()) for k in (args.kv or "").split(",") if k.strip()]
    server = Server(args.host, args.port, args.api_key, args.timeout)

    start = not args.no_start and server.is_local() and not port_open(server.connect_host, args.port)
    if start:
        script = args.server_script or DEFAULT_SERVER_SCRIPT
        if not os.path.isfile(script):
            raise BenchError(f"nothing listens on port {args.port} and there is no {script}; "
                             "start a server, or give --server-script")
        others = running_llama_servers()
        if others and not args.force_start:
            raise BenchError(f"nothing listens on port {args.port}, but a llama-server runs ({'; '.join(others)}). "
                             "Benchmark it with --port, or stop it first (a second one would share the GPU)")
        exe, script_args, env = parse_server_script(script)
        script_args = script_model(script_args, chosen, exact)
        print(f"Server {server.base}: nothing listens there, starting it from {script}")
    else:
        if args.server_script:
            raise BenchError(f"a server already listens on port {args.port}; stop it or choose another --port "
                             "to start one from --server-script")
        print(f"Server {server.base} (already running)")

    results, failures = [], []
    for index, wanted in enumerate(kvs or [None]):
        own = None
        try:
            if start:
                run_args = clean_args(script_args, args.host, args.port, wanted)
                kv = kv_of(run_args)
                stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                print(f"\nKV {kv}")
                own = OwnServer(server, exe, run_args, env, f"{kv.replace('/', '-')}-{stamp}")
                info = probe(server, run_args)
            else:
                info = server_for_kv(server, wanted, several=len(kvs) > 1, first=index == 0)
                if info is None:
                    print(f"KV {wanted}: skipped")
                    continue
                kv = wanted or info["kv"]
                if kv is None:
                    raise BenchError("the KV type of this server cannot be read; give --kv (q4, q5 or q8)")
            bench(server, info, kv, args, models, chosen, exact, prompts, results, failures)
        except BenchError as err:
            if not start:
                raise
            failures.append(f"KV {wanted}: {err}")
            print(f"    FAILED: {err}")
        finally:
            if own:
                own.stop()

    if results:
        print(f"\n{'KV':<6} {'prompt':<8} {'prompt tok':>10} {'PP s':>8} {'PP tok/s':>9} "
              f"{'gen tok':>8} {'TG s':>8} {'TG tok/s':>9} {'spread PP/TG':>13}")
        for _, r in results:
            print(f"{r['kv']:<6} {r['prompt_id']:<8} {r['prompt_tokens']:>10,} {float(r['pp_time_s']):>8.2f} "
                  f"{float(r['pp_tok_s']):>9,.1f} {r['gen_tokens']:>8,} {float(r['tg_time_s']):>8.2f} "
                  f"{float(r['tg_tok_s']):>9,.1f} {r['pp_spread_pct']:>5}% {r['tg_spread_pct']:>5}%")
        for path in sorted({p for p, _ in results}):
            print(f"\nCSV: {path}")
        if any(os.path.basename(p) == "qwen4-runs.csv" for p, _ in results):
            print("Charts: python tools/perf-charts/qwen4_perf_charts.py")
    for failure in failures:
        print(f"FAILED {failure}")
    return 1 if failures or not results else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BenchError as err:
        print(f"error: {err}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nstopped; rows already written are kept", file=sys.stderr)
        sys.exit(130)
