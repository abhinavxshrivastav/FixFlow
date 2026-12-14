"""Optional local LLM for Hindi, used only for text the stored lexicon / translations do not cover.

Runs on this machine, never over the network: either a GGUF model loaded in-process with llama-cpp-python
(LOCAL_LLM_GGUF=path/to/model.gguf) or an OpenAI-compatible server on localhost (LOCAL_LLM_URL, e.g. Ollama at
http://127.0.0.1:11434/v1 with LOCAL_LLM_MODEL). Non-local URLs are refused. Every answer is stored in a local
SQLite file (LOCAL_LLM_STORE), so the same text is translated once and always gets the same translation.
Not configured -> enabled() is False and FixFlow uses the stored text only.
"""
import json
import logging
import os
import re
import sqlite3
import threading
from functools import lru_cache
from urllib.parse import urlparse

from . import config

log = logging.getLogger("local_llm")
GGUF = os.getenv("LOCAL_LLM_GGUF", "").strip()
URL = os.getenv("LOCAL_LLM_URL", "").strip().rstrip("/")
MODEL = os.getenv("LOCAL_LLM_MODEL", "").strip()
TIMEOUT = float(os.getenv("LOCAL_LLM_TIMEOUT_S", "60"))
STORE = os.getenv("LOCAL_LLM_STORE", str(config.ROOT / "models_cache" / "local_translations.sqlite"))
MIN_UNDERSTOOD = float(os.getenv("LOCAL_LLM_MIN_UNDERSTOOD", "0.75"))   # lexicon share below which input goes to the LLM
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
_lock = threading.Lock()
LANG_NAMES = {"hi": "Hindi"}


def _url_ok() -> bool:
    return bool(URL) and (urlparse(URL).hostname or "") in _LOCAL_HOSTS


def enabled() -> bool:
    return (bool(GGUF) and os.path.exists(GGUF)) or _url_ok()


def name() -> str:
    return os.path.basename(GGUF) if GGUF else (MODEL or "local")


@lru_cache(maxsize=1)
def _llama():
    from llama_cpp import Llama        # optional dependency: pip install llama-cpp-python
    return Llama(model_path=GGUF, n_ctx=4096, n_threads=max(1, (os.cpu_count() or 2) - 1), verbose=False, seed=0)


def _chat(system: str, user: str, max_tokens: int = 1024) -> str | None:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        if GGUF and os.path.exists(GGUF):
            with _lock:
                r = _llama().create_chat_completion(messages=msgs, temperature=0, max_tokens=max_tokens)
            return r["choices"][0]["message"]["content"]
        if _url_ok():
            import httpx
            r = httpx.post(f"{URL}/chat/completions", timeout=TIMEOUT,
                           json={"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": max_tokens})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
    except Exception as e:                      # a failing local model must never break an answer
        log.warning("local LLM failed: %s", e)
    return None


def _db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(STORE), exist_ok=True)
    db = sqlite3.connect(STORE)
    db.execute("CREATE TABLE IF NOT EXISTS tr (kind TEXT, src TEXT, out TEXT, model TEXT, PRIMARY KEY (kind, src))")
    return db


def _stored(kind: str, texts: list[str]) -> dict:
    with _lock, _db() as db:
        q = f"SELECT src, out FROM tr WHERE kind=? AND src IN ({','.join('?' * len(texts))})"
        return dict(db.execute(q, [kind, *texts]).fetchall()) if texts else {}


def _save(kind: str, pairs: dict) -> None:
    with _lock, _db() as db:
        db.executemany("INSERT OR REPLACE INTO tr VALUES (?,?,?,?)", [(kind, s, o, name()) for s, o in pairs.items()])


def translate(texts: list[str], lang: str = "hi") -> dict:
    """{english: translation} for the texts it could translate (stored answers first)."""
    kind = f"en->{lang}"
    done = _stored(kind, texts)
    todo = [t for t in texts if t not in done]
    if todo:
        system = (f"You translate short troubleshooting texts from English to {LANG_NAMES.get(lang, lang)}. Use simple, polite "
                  "everyday language (imperative with -ें). Keep menu, button and app names, error codes and brand names exactly "
                  "in English as written. Do not add or drop information. Answer only with a JSON array of strings, one "
                  "translation per input, in the same order.")
        raw = _chat(system, json.dumps(todo, ensure_ascii=False), max_tokens=200 + 120 * len(todo))
        try:
            arr = json.loads(re.search(r"\[.*\]", raw or "", re.S).group(0))
            new = {s: o.strip() for s, o in zip(todo, arr) if isinstance(o, str) and o.strip() and not re.search(r"https?:|www\.", o)}
            if len(arr) == len(todo):
                _save(kind, new)
                done.update(new)
        except Exception:
            log.warning("local LLM returned no usable translation")
    return done


def to_english(text: str) -> str | None:
    """English translation of a Hindi / Hinglish complaint (stored answers first)."""
    done = _stored("hi->en", [text])
    if text in done:
        return done[text]
    system = ("Translate this customer complaint about a phone or home appliance from Hindi or Hinglish into plain English. "
              "Keep device names, error codes and brand names. Answer with the English sentence only.")
    raw = (_chat(system, text, max_tokens=120) or "").strip().strip('"').splitlines()
    out = raw[0].strip() if raw else ""
    if out and not re.search(r"[\u0900-\u097F]", out):
        _save("hi->en", {text: out})
        return out
    return None
