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
import time
from functools import lru_cache
from urllib.parse import urlparse

from . import config

log = logging.getLogger("local_llm")
GGUF = os.getenv("LOCAL_LLM_GGUF", "").strip()
if GGUF and not os.path.isabs(GGUF):                 # relative paths are relative to the project folder
    GGUF = str(config.ROOT / GGUF)
URL = os.getenv("LOCAL_LLM_URL", "").strip().rstrip("/")
MODEL = os.getenv("LOCAL_LLM_MODEL", "").strip()
TIMEOUT = float(os.getenv("LOCAL_LLM_TIMEOUT_S", "60"))
STORE = os.getenv("LOCAL_LLM_STORE", str(config.ROOT / "models_cache" / "local_translations.sqlite"))
MIN_UNDERSTOOD = float(os.getenv("LOCAL_LLM_MIN_UNDERSTOOD", "0.75"))   # lexicon share below which input goes to the LLM
# a translation is kept only if translating it back to English means the same (cosine of the two English texts)
MIN_BACK_SIM = float(os.getenv("LOCAL_LLM_MIN_BACK_SIM", "0.92"))
BUDGET_S = float(os.getenv("LOCAL_LLM_BUDGET_S", "20"))   # translation time per answer; the rest stays English this time
# brand or model names ("Samsung", "Galaxy A12") that the complainant did not write
_BRANDS = re.compile(r"(?i)\b(?:samsung|galaxy|bixby|apple|iphone|xiaomi|redmi|oneplus|vivo|oppo|realme|lg|sony|whirlpool|bosch|ifb)\b"
                     r"|(?-i:\b[A-Z]{1,2}\d{1,3}[A-Za-z]?\b)")
_NEG = re.compile(r"(?i)\b(?:not|no|never|don't|doesn't|isn't|aren't|won't|can't|cannot|without|avoid)\b|n't\b")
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


def _examples(lang: str, n: int = 8) -> list[tuple[str, str]]:
    """A fixed handful of our own stored translations, shown to the model as the style and vocabulary to follow."""
    from . import i18n
    strings = i18n._output_store(lang)["strings"]
    want = ["Make sure the power plug is firmly in the outlet.", "Unplug the TV for 60 seconds.", "Press the Source button on the remote.",
            "Make sure the TV is not muted.", "Rinse the filter under warm water.", "Check that the end of the hose is not blocked.",
            "If there is still no sound, contact customer support to arrange a repair.", "Turn off the water taps."]
    return [(w, strings[w]) for w in want if w in strings][:n]


def _back_ok(src: str, out: str) -> bool:
    """Translate `out` back to English and check it still means `src` (embedding cosine)."""
    from . import embed
    back = (_chat("Translate this Hindi text into plain English. Answer with the English text only.", out, max_tokens=160) or "").strip()
    if not back:
        return False
    sim = float(embed.embed_one(src.lower()) @ embed.embed_one(back.lower()))
    same_polarity = bool(_NEG.search(src)) == bool(_NEG.search(back))     # embeddings cannot see a lost or added "not"
    log.info("back-translation %.2f%s: %r -> %r", sim, "" if same_polarity else " (negation changed)", src, back)
    return sim >= MIN_BACK_SIM and same_polarity


def translate(texts: list[str], lang: str = "hi") -> dict:
    """{english: translation} for the texts it could translate well (stored answers first). Each new translation is
    checked by translating it back; one that changed the meaning is dropped (the caller then shows English)."""
    kind = f"en->{lang}"
    done = _stored(kind, texts)
    todo = [t for t in texts if t not in done]
    if todo:
        ex = "\n".join(f"{e} => {h}" for e, h in _examples(lang))
        system = (f"You translate short troubleshooting texts from English to {LANG_NAMES.get(lang, lang)}. Use simple, polite "
                  "everyday language (imperative with -ें). Keep menu, button and app names, error codes and brand names exactly "
                  "in English as written. Do not add or drop information. Examples:\n" + ex)
        new, t0 = {}, time.perf_counter()
        for t in todo:                           # one at a time: small models lose track of long JSON lists
            if time.perf_counter() - t0 > BUDGET_S:
                log.info("local LLM budget used up: %d texts left in English for now", len(todo) - len(new))
                break
            out = (_chat(system, t, max_tokens=200) or "").strip().strip('"').split("\n")[0].strip()
            if out.startswith(t + " =>"):
                out = out[len(t) + 3:].strip()
            if out and re.search(r"[\u0900-\u097F]", out) and not re.search(r"https?:|www\.", out) and _back_ok(t, out):
                new[t] = out
            else:
                log.info("local LLM translation rejected: %r -> %r", t, out)
        if new:
            _save(kind, new)
            done.update(new)
    return done


def to_english(text: str) -> str | None:
    """English translation of a Hindi / Hinglish complaint (stored answers first)."""
    done = _stored("hi->en", [text])
    if text in done:
        return done[text]
    system = ("Translate this customer complaint from Hindi or Hinglish into plain English, word for word. Never add a brand, "
              "model or device that is not in the text: if it only says 'machine', write 'machine'. Keep error codes. "
              "Answer with the English sentence only.")
    raw = (_chat(system, text, max_tokens=120) or "").strip().strip('"').splitlines()
    out = raw[0].strip() if raw else ""
    invented = [b for b in _BRANDS.findall(out) if b.lower() not in text.lower()]
    if invented:
        log.info("local LLM added %s to %r: rejected", invented, text)
        out = ""
    if out and not re.search(r"[\u0900-\u097F]", out):
        _save("hi->en", {text: out})
        return out
    return None
