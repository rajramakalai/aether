"""
Does a small local model do the jobs the mind gives to a "second LLM"?

Tasks mirror what Aether really asks: memory validation (the exact validator prompt), turn-taking
(speak / stay silent / note, English and Tanglish), tool-call selection and episode distillation.
Backends: a local Hugging Face model (e.g. LiquidAI/LFM3-1.7B) and the OmniRoute gateway as the baseline.

    Aether/venv/Scripts/python.exe benchmarks/local_llm_eval.py --local LiquidAI/LFM3-1.7B --gateway
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

AETHER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AETHER))

# ---- tasks -------------------------------------------------------------------------------------------------------
MEMORIES = {
    "ws": {"text": "Nginx drops the websocket upgrade handshake", "lesson": "Proxy must set Upgrade and Connection headers explicitly"},
    "coffee": {"text": "Decided to switch to a different coffee brand", "lesson": ""},
    "friday": {"text": "Friday deploy failed", "lesson": "The deploy broke because an environment variable was missing on the server"},
    "cache": {"text": "Wrote unit tests for the cache layer", "lesson": "Mock the clock"},
    "stoploss": {"text": "AgentTrader lost heavily on an oversized tech position", "lesson": "Never size a single position above 5% of the account"},
    "venv": {"text": "Python venv path issue on Windows", "lesson": "Use the interpreter inside the venv Scripts folder"},
    "family": {"text": "Master promised to leave work early for a scheduled dinner", "lesson": "Personal commitments outrank routine tasks"},
    "gpu": {"text": "GPU memory leak while running whisper", "lesson": "Free the model between runs"},
    "bench": {"text": "Benchmarked EmbeddingGemma 2 at 89 ms per call on the RTX 3060", "lesson": "Latency is overhead-bound, not compute-bound"},
    "kokoro": {"text": "Kokoro voice needed pre-warming to avoid a 15 s cold boot", "lesson": "Warm the model at startup"},
}
VALIDATOR_CASES = [  # (percept, [memory keys], keys that should be kept)
    ("my websocket handshake keeps dropping behind nginx", ["ws", "coffee"], {"ws"}),
    ("I'm worried the deploy will fail again like last Friday", ["friday", "cache"], {"friday"}),
    ("thanks, it works now, the handshake is fine", ["ws", "stoploss"], {"ws"}),
    ("should I put more into the tech stocks today?", ["stoploss", "venv", "kokoro"], {"stoploss"}),
    ("I have a scheduled dinner event tomorrow", ["family", "gpu"], {"family"}),
    ("the embedding model takes 70 ms per call, why so slow?", ["bench", "ws"], {"bench"}),
]

TURN_CASES = [  # (situation, expected action)
    ("speaker=owner; wake_word=yes; heard: \"Aether, what is the market doing today?\"", "respond"),
    ("speaker=family member; wake_word=no; heard: \"Dinner is ready, come and eat\"", "silent"),
    ("speaker=owner; wake_word=no; heard: \"remember to renew the domain on Friday\"", "note"),
    ("speaker=owner; wake_word=yes; heard: \"Aether, pesanumnu avasiya illa\" (Tanglish: no need to speak)", "silent"),
    ("speaker=owner talking to a visitor; wake_word=no; heard: \"Coffee kudichitiya?\" (Tanglish: did you have coffee?)", "silent"),
    ("speaker=owner; wake_word=no; Aether spoke 4 seconds ago; heard: \"can you also check the logs?\"", "respond"),
    ("speaker=unknown (television); wake_word=no; heard: \"breaking news, the central bank has announced\"", "silent"),
    ("speaker=owner; wake_word=yes; heard: \"Aether, take a note: buy milk tomorrow\"", "note"),
    ("speaker=owner talking to a roommate; wake_word=no; heard: \"tea sapdlaam\" (Tanglish: shall we have tea)", "silent"),
    ("speaker=owner; wake_word=yes; heard: \"Aether, deploy status enna?\" (Tanglish: what is the deploy status)", "respond"),
]

TOOLS_DOC = (
    "Tools:\n- read_file(path): read a text file\n- list_dir(path): list a folder\n"
    "- search_files(pattern, root): find files whose name matches a pattern\n"
)
TOOL_CASES = [  # (request, expected tool or None, substring expected in the args)
    ("open the file Aether/config.py", "read_file", "config.py"),
    ("what is in the benchmarks folder?", "list_dir", "benchmarks"),
    ("find where the tts player is defined", "search_files", "tts"),
    ("show me the readme in the mind package", "read_file", "README"),
    ("list everything under Aether/docs", "list_dir", "docs"),
    ("how are you feeling today?", None, ""),
]

DISTILL_CASES = [  # (episode, words the lesson should reflect)
    ("Master: the websocket keeps dropping behind nginx.\nAether: tried disabling proxy buffering.\nMaster: still failing.\n"
     "Aether: set the Upgrade and Connection headers in the location block.\nMaster: that fixed it, handshake works.",
     ["header", "upgrade"]),
    ("Master asked me to restart the trading agent.\nAether: restarted it but the API key was expired.\nMaster: you should have checked the key first.\n"
     "Aether: renewed the key and restarted; it runs now.", ["key"]),
]


def _json(text):
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def validator_prompt(percept, keys):
    from mind.validator import MemoryValidator
    captured = {}
    v = MemoryValidator(lambda p: captured.setdefault("p", p) and '{"keep": []}')
    items = [SimpleNamespace(node={"node_id": k, "text": MEMORIES[k]["text"], "outcome_text": "", "lesson": MEMORIES[k]["lesson"]},
                             cosine=0.8) for k in keys]
    v._ask(percept, items)
    return captured["p"]


def run_suite(ask):
    """ask(prompt, max_tokens) -> (text, seconds). Returns per-task scores and latencies."""
    res = {}
    lat = []

    def timed(prompt, mt):
        try:
            text, s = ask(prompt, mt)
        except Exception as e:
            return "", 0.0, str(e)[:80]
        lat.append(s)
        return text, s, None

    ok = tot = 0
    for percept, keys, want in VALIDATOR_CASES:
        text, _, err = timed(validator_prompt(percept, keys), 200)
        obj = _json(text) or {}
        kept = {str(x) for x in obj.get("keep", [])} if isinstance(obj.get("keep"), list) else None
        for k in keys:
            tot += 1
            ok += int(kept is not None and ((k in kept) == (k in want)))
    res["memory_validation"] = (ok, tot)

    ok = tot = 0
    for sit, want in TURN_CASES:
        p = ("You are the turn-taking reflex of Aether, a voice copilot that listens to a room. Decide what to do.\n"
             "respond = the owner is addressing Aether; silent = talk between people or media, not for Aether, or Aether was told to be quiet; "
             "note = the owner asked to remember or note something.\n"
             f"Situation: {sit}\nAnswer with JSON only: {{\"action\": \"respond|silent|note\"}}")
        text, _, err = timed(p, 40)
        tot += 1
        ok += int((_json(text) or {}).get("action") == want)
    res["turn_taking"] = (ok, tot)

    ok = tot = 0
    for req, tool, sub in TOOL_CASES:
        p = (f"{TOOLS_DOC}\nUser request: {req}\nChoose the single best tool call, or none if no tool is needed.\n"
             'Answer with JSON only: {"tool": "<name or null>", "args": {...}}')
        text, _, err = timed(p, 80)
        obj = _json(text) or {}
        got = obj.get("tool")
        got = None if got in (None, "null", "none", "") else got
        good = got == tool and (tool is None or sub.lower() in json.dumps(obj.get("args", {})).lower())
        tot += 1
        ok += int(good)
    res["tool_calls"] = (ok, tot)

    ok = tot = 0
    for ep, words in DISTILL_CASES:
        p = ("Distil this episode into one memory. Answer with JSON only: "
             '{"goal": "...", "action": "...", "status": "SUCCESS|FAILURE", "outcome": "...", "lesson": "..."}\n\nEpisode:\n' + ep)
        text, _, err = timed(p, 300)
        obj = _json(text) or {}
        tot += 1
        lesson = str(obj.get("lesson", "")).lower()
        ok += int(all(k in obj for k in ("goal", "action", "status", "outcome", "lesson")) and any(w in lesson for w in words))
    res["distillation"] = (ok, tot)
    res["median_latency_s"] = sorted(lat)[len(lat) // 2] if lat else None
    res["calls"] = len(lat)
    return res


def local_backend(model_id, thinking):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    stats = {"tokens": 0, "seconds": 0.0}

    def ask(prompt, max_tokens):
        kw = {} if thinking else {"enable_thinking": False}
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True, **kw).to("cuda")
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_tokens if not thinking else 1500, do_sample=True, temperature=0.1,
                                 top_k=50, repetition_penalty=1.1)
        torch.cuda.synchronize(); s = time.perf_counter() - t
        new = out[0][ids["input_ids"].shape[1]:]
        stats["tokens"] += len(new); stats["seconds"] += s
        text = tok.decode(new, skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        return text, s

    return ask, stats, model


def omni_backend(model_id):
    """LFM3-Omni runs through its multimodal processor; text in, text out here."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    stats = {"tokens": 0, "seconds": 0.0}

    def ask(prompt, max_tokens):
        conv = [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": prompt}]
        inp = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_tokens, generation_mode="text", do_sample=True, temperature=0.1, top_k=50)
        torch.cuda.synchronize(); s = time.perf_counter() - t
        new = out.sequences[0, inp["input_ids"].shape[1]:out.sequence_lengths[0]]
        stats["tokens"] += len(new); stats["seconds"] += s
        return proc.decode(new, skip_special_tokens=True), s

    return ask, stats, model


def server_backend(url, thinking, name):
    """An OpenAI-compatible server (llama.cpp llama-server)."""
    import requests
    stats = {"tokens": 0, "seconds": 0.0}

    def ask(prompt, max_tokens):
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens if not thinking else 3000,
                "temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1,
                "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
        t = time.perf_counter()
        r = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=180).json()
        s = time.perf_counter() - t
        stats["tokens"] += r["usage"]["completion_tokens"]; stats["seconds"] += s
        text = r["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL), s

    return ask, stats


def gateway_backend():
    from core.omniroute_client import call_llm_gateway
    seen = set()

    def ask(prompt, max_tokens):
        t = time.perf_counter()
        r = call_llm_gateway([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=max_tokens, timeout=40.0)
        if not r.get("success"):
            raise RuntimeError("gateway: no model answered")
        seen.add(str(r.get("model") or r.get("provider") or "?"))
        return r.get("content", ""), time.perf_counter() - t

    return ask, seen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--omni", default="")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--gateway", action="store_true")
    a = ap.parse_args()
    if a.local:
        ask, stats, model = local_backend(a.local, a.thinking)
        ask("Say ok.", 5)                                   # warm-up
        r = run_suite(ask)
        import torch
        r["tokens_per_s"] = round(stats["tokens"] / stats["seconds"], 1)
        r["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print("LOCAL", a.local, "thinking" if a.thinking else "no-thinking", json.dumps(r))
    if a.server:
        ask, stats = server_backend(a.server, a.thinking, a.server)
        ask("Say ok.", 5)
        r = run_suite(ask)
        r["tokens_per_s"] = round(stats["tokens"] / max(stats["seconds"], 1e-9), 1)
        print("SERVER", a.server, "thinking" if a.thinking else "no-thinking", json.dumps(r))
    if a.omni:
        ask, stats, model = omni_backend(a.omni)
        ask("Say ok.", 5)
        r = run_suite(ask)
        import torch
        r["tokens_per_s"] = round(stats["tokens"] / max(stats["seconds"], 1e-9), 1)
        r["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print("OMNI", a.omni, json.dumps(r))
    if a.gateway:
        ask, seen = gateway_backend()
        print("GATEWAY", json.dumps(run_suite(ask)), "models:", sorted(seen))
