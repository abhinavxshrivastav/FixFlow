"""Hindi and Hinglish support, fully offline.

Input:  a complaint in Hindi (Devanagari) or Hinglish (romanised Hindi) is rewritten into an English "pivot"
        complaint with the stored lexicon (data/i18n/hi_input.json). If the lexicon leaves too many words
        unknown and a local LLM is configured (app/local_llm.py), the local LLM translates it instead.
        The English engine (detection, symptoms, cache, knowledge base, extraction, contract gate) then runs
        on the pivot unchanged, so English behaviour is untouched.
Output: an English plan (already contract-checked) is shown in Hindi with stored translations
        (data/i18n/hi_output.json: whole strings, then patterns); text with no stored translation goes to the
        local LLM when one is configured, else stays in English. Deeplinks are never translated.
"""
import json
import re
import unicodedata
from functools import lru_cache

from . import config

I18N_DIR = config.ROOT / "data" / "i18n"
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN_WORD = re.compile(r"[a-z]+")
LANGS = ("en", "hi")
# Latin function words that are also ordinary English words: never dropped, even in Hinglish
_ENGLISH_TOO = {"to", "the", "me", "main", "on", "par", "hi", "aa", "jab"}


def normalise(text: str) -> str:
    """Lower-case Latin, drop the Hindi nukta and chandrabindu variants, punctuation to spaces."""
    t = unicodedata.normalize("NFC", text or "")
    t = unicodedata.normalize("NFD", t).replace("़", "")         # ज़ -> ज, ड़ -> ड, फ़ -> फ
    t = unicodedata.normalize("NFC", t).replace("ँ", "ं")   # ँ -> ं
    t = t.replace("।", " ").replace("॥", " ")              # danda
    t = re.sub(r"[^\wऀ-ॿ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()


@lru_cache(maxsize=1)
def _input_lexicon() -> dict:
    raw = json.loads((I18N_DIR / "hi_input.json").read_text(encoding="utf-8"))
    neg = raw["neg"]
    phrases = [(re.compile(r"(?<!\S)(?:" + normalise_rx(rx.replace("{NEG}", neg)) + r")(?!\S)", re.IGNORECASE), en)
               for rx, en in raw["phrases"]]
    words = {}
    for en, forms in raw["words"].items():
        for f in forms:
            words[normalise(f)] = en
    func_hi = {normalise(w) for w in raw["function_words"]["hi"]}
    func_lat = {w for w in raw["function_words"]["hinglish"] if w not in _ENGLISH_TOO}
    markers = set(raw["hinglish_markers"])
    return {"phrases": phrases, "words": words, "func_hi": func_hi, "func_lat": func_lat, "markers": markers}


def normalise_rx(rx: str) -> str:
    """Apply the same nukta / chandrabindu normalisation to the Devanagari inside a regex."""
    t = unicodedata.normalize("NFD", rx).replace("़", "")
    return unicodedata.normalize("NFC", t).replace("ँ", "ं")


@lru_cache(maxsize=1)
def _english_vocab() -> frozenset:
    """Words the English engine knows: every word of the knowledge-base articles, the device registry and the
    symptom lexicon, plus everyday words. Used only to measure how much of a Hinglish complaint was understood."""
    from . import devices, enrich_rules, kb
    text = [json.dumps(devices.registry().groups), " ".join(d.noun + " " + d.short for d in devices.all_devices())]
    idx = kb._index()
    for a in (idx["articles"] if isinstance(idx, dict) else idx[0]):
        text.append(a["title"])
        text.append(json.dumps(a.get("siis_response", "")))
    text += [s[1] + " " + s[4] for s in enrich_rules.SYMPTOMS]
    text += [s[1] + " " + s[4] for s, _ in enrich_rules.DEVICE_SYMPTOMS]
    text.append("my is are was it this that what why how not no very after before when every keeps always again new old "
                "fine work works working phone tv netflix youtube app apps game video hdmi wifi bluetooth spin sound")
    return frozenset(_LATIN_WORD.findall(" ".join(text).lower()))


def detect_lang(text: str) -> str:
    """'hi' (Devanagari), 'hinglish' (romanised Hindi: 2 different marker words) or 'en'."""
    t = text or ""
    letters = [c for c in t if c.isalpha()]
    if letters and sum(bool(_DEVANAGARI.match(c)) for c in letters) / len(letters) >= 0.2:
        return "hi"
    words = set(_LATIN_WORD.findall(t.lower()))
    return "hinglish" if len(words & _input_lexicon()["markers"]) >= 2 else "en"


def to_english(text: str, lang: str | None = None) -> tuple[str, float]:
    """English pivot of a Hindi / Hinglish complaint with the stored lexicon, and the share of its words that
    were understood (1.0 = every word mapped). English text is returned unchanged."""
    lang = lang or detect_lang(text)
    if lang == "en":
        return text, 1.0
    lex = _input_lexicon()
    t = " " + normalise(text) + " "
    marks: list[str] = []                       # phrase results are protected from the word pass
    for rx, en in lex["phrases"]:
        def keep(_m, en=en):
            marks.append(en)
            return f" \x00{len(marks) - 1}\x00 "
        t = rx.sub(keep, t)
    out, known, total = [], 0, 0
    vocab = _english_vocab()
    for tok in t.split():
        if tok.startswith("\x00"):
            out.append(marks[int(tok.strip("\x00"))])
            known += 1
            total += 1
            continue
        total += 1
        if tok in lex["words"]:
            out.append(lex["words"][tok])
            known += 1
        elif tok in lex["func_hi"] or tok in lex["func_lat"] or tok in _ENGLISH_TOO and lang == "hinglish" and tok not in vocab:
            known += 1                          # grammar word: understood, nothing to keep
        elif _DEVANAGARI.search(tok):
            out.append(tok)                     # unknown Hindi word: kept, counts as not understood
        else:
            out.append(tok)                     # Latin: English words (or codes like 5e) are understood
            known += bool(tok in vocab or re.fullmatch(r"[a-z]{0,2}\d+[a-z]{0,2}|\d+", tok))
    pivot = re.sub(r"\s+", " ", " ".join(out)).strip()
    pivot = re.sub(r"\b(\d?[a-z]{1,2}\d?)\b(?= error\b)", lambda m: m.group(1).upper(), pivot)   # "5e error" -> "5E error"
    pivot = re.sub(r"\b(\d[a-z]|[a-z]\d)\b", lambda m: m.group(1).upper(), pivot)
    return pivot, (known / total if total else 1.0)


# --- output ------------------------------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _output_store(lang: str) -> dict:
    path = I18N_DIR / f"{lang}_output.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"strings": {}, "patterns": [], "terms": {}}
    return {"strings": raw["strings"], "terms": raw.get("terms", {}),
            "patterns": [(re.compile(rx), tpl) for rx, tpl in raw.get("patterns", [])]}


def stored_translation(text: str, lang: str = "hi") -> str | None:
    """Stored translation of one display string (whole string, then patterns), or None."""
    store = _output_store(lang)
    if text in store["strings"]:
        return store["strings"][text]
    for rx, tpl in store["patterns"]:
        m = rx.match(text)
        if m:
            g = m.group(1) if m.groups() else ""
            return tpl.replace("{1}", store["terms"].get(g, store["strings"].get(g, g)))
    return None


def translate_texts(texts: list[str], lang: str = "hi") -> tuple[dict, dict]:
    """{english: translation} for every text, and counts by source: stored / local_llm / untranslated.
    Texts with no stored translation go to the local LLM in one batch when it is configured."""
    from . import local_llm
    out, missing = {}, []
    for t in dict.fromkeys(texts):
        s = stored_translation(t, lang)
        if s is None:
            missing.append(t)
        else:
            out[t] = s
    counts = {"stored": len(out), "local_llm": 0, "untranslated": 0}
    if missing:
        got = local_llm.translate(missing, lang) if local_llm.enabled() else {}
        for t in missing:
            if got.get(t):
                out[t] = got[t]
                counts["local_llm"] += 1
            else:
                out[t] = t                        # shown in English rather than invented
                counts["untranslated"] += 1
    return out, counts


def translate_envelope(env: dict, lang: str = "hi") -> dict:
    """The answer with every display field (goal, title, action name, description, steps) in `lang`.
    The English plan, which passed the contract gate, is kept under meta.english; deeplinks, categories and
    scores are not touched."""
    import copy
    contexts = env.get("response", {}).get("contexts", [])
    texts = []
    for c in contexts:
        texts += [c["goal"], c["title"]]
        for a in c["actions"]:
            texts += [a["actionName"], a["description"]] + [s for g in a["stepGroups"] for s in g["steps"]]
    tr, counts = translate_texts(texts, lang)
    out = copy.deepcopy(env)
    out["meta"]["english"] = {"query_variations": env["query_variations"], "response": env["response"]}
    for c in out["response"]["contexts"]:
        c["goal"], c["title"] = tr[c["goal"]], tr[c["title"]]
        for a in c["actions"]:
            a["actionName"], a["description"] = tr[a["actionName"]], tr[a["description"]]
            for g in a["stepGroups"]:
                g["steps"] = [tr[s] for s in g["steps"]]
    out["meta"]["translation"] = counts
    return out


def understand(query: str, lang: str) -> tuple[str, float, str]:
    """English pivot of a Hindi / Hinglish complaint: (pivot, share understood, how). The stored lexicon first;
    if it understood too little and a local LLM is configured, the local LLM's translation is used instead."""
    from . import local_llm
    from . import devices
    pivot, understood = to_english(query, lang)
    if understood < local_llm.MIN_UNDERSTOOD and local_llm.enabled():
        got = local_llm.to_english(query)
        # the model may not change which device the complaint is about (small models invent one: "machine" -> "air
        # conditioner"); the word list's reading of the device wins, the model only fills in the problem
        if got and devices.detect_with_source(got)[0].id == devices.detect_with_source(pivot)[0].id:
            return got, understood, "local_llm"
    return pivot, understood, "lexicon"
