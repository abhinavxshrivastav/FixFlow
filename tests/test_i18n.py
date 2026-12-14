"""Hindi / Hinglish support (offline): language detection, the English pivot, stored Hindi answers, and that
English behaviour (the Theme 02 contract) is untouched."""
import json
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import i18n, kb, kit, local_llm, pipeline, validators
from app.main import app

ROOT = Path(__file__).resolve().parents[1]
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _articles():
    idx = kb._index()
    return idx["articles"] if isinstance(idx, dict) else idx[0]


@pytest.mark.parametrize("text,lang", [
    ("वॉशिंग मशीन से पानी नहीं निकल रहा", "hi"),
    ("मेरे TV में sound नहीं आ रहा", "hi"),
    ("TV mein awaaz nahi aa rahi", "hinglish"),
    ("machine mein error aa raha hai", "hinglish"),
    ("my washing machine won't drain", "en"),
    ("My Nexa X1 screen goes black when I open the camera", "en"),
])
def test_language_detection(text, lang):
    assert i18n.detect_lang(text) == lang


def test_hackathon_english_complaints_stay_english():
    qs = [r["original_query"] for r in kit.siis_rows()] + kit.input_queries()
    assert qs and all(i18n.detect_lang(q) == "en" for q in qs)


@pytest.mark.parametrize("text,pivot", [
    ("टीवी में आवाज़ नहीं आ रही", "TV no sound"),
    ("washing machine ka darwaza nahi khul raha", "washing machine door won't open"),
    ("वाशिंग मशीन में पानी नहीं भर रहा", "washing machine won't fill with water"),
    ("washing machine se paani nahi nikal raha, 5E error aa raha hai", "washing machine water won't drain 5E error"),
])
def test_english_pivot(text, pivot):
    assert i18n.to_english(text) == (pivot, 1.0)


def test_english_answers_are_unchanged_and_not_translated():
    env = pipeline.troubleshoot("my TV has no sound", use_cache=False)
    assert env["meta"]["lang"] == "en" and "english" not in env["meta"] and "input_lang" not in env["meta"]


def _washer_answer(lang=None):
    q = "वॉशिंग मशीन से पानी नहीं निकल रहा"
    art = kb.search(i18n.to_english(q)[0], group="washer")[0]
    return pipeline.troubleshoot(q, art["siis_response"], use_cache=False, lang=lang)


def test_hindi_answer_keeps_the_checked_english_plan_and_never_touches_deeplinks():
    env = _washer_answer()
    m = env["meta"]
    assert m["lang"] == "hi" and m["input_lang"] == "hi" and m["device"] == "washer" and m["translation"]["untranslated"] == 0
    en = {"query": env["query"], "query_variations": m["english"]["query_variations"], "response": m["english"]["response"],
          "meta": {k: v for k, v in m.items() if k != "english"}}
    assert validators.check_envelope(en) == []                   # the English plan passed the contract gate
    assert validators.check_schema(env["response"]) == []        # the Hindi answer still has the contract's shape
    for hi, eng in zip(env["response"]["contexts"], m["english"]["response"]["contexts"]):
        assert DEVANAGARI.search(hi["title"]) and DEVANAGARI.search(hi["goal"])
        for a, b in zip(hi["actions"], eng["actions"]):
            assert a["category"] == b["category"] and DEVANAGARI.search(a["actionName"]) and DEVANAGARI.search(a["description"])
            for ga, gb in zip(a["stepGroups"], b["stepGroups"]):
                assert ga.get("actionableDeeplink") == gb.get("actionableDeeplink")
                assert ga.get("validationDeeplink") == gb.get("validationDeeplink")
                assert all(DEVANAGARI.search(s) for s in ga["steps"])


def test_caller_can_choose_the_answer_language():
    assert _washer_answer("en")["meta"]["lang"] == "en"
    assert _washer_answer("en")["response"] == _washer_answer("en")["meta"].get("english", _washer_answer("en"))["response"]
    hinglish = pipeline.troubleshoot("TV mein awaaz nahi aa rahi", use_cache=False)
    assert hinglish["meta"]["lang"] == "en" and hinglish["meta"]["input_lang"] == "hinglish"   # Hinglish -> English by default


def test_every_offline_answer_string_has_stored_hindi():
    """Plans built from every knowledge-base article and every shipped cached plan: all text has stored Hindi."""
    texts = set()
    def take(env):
        for c in env["response"]["contexts"]:
            texts.update([c["goal"], c["title"]])
            for a in c["actions"]:
                texts.update([a["actionName"], a["description"]] + [s for g in a["stepGroups"] for s in g["steps"]])
    for a in _articles():
        take(pipeline._troubleshoot_en(a["title"], a["siis_response"], use_cache=False))
        assert i18n.stored_translation(a["title"]), a["title"]
    db = sqlite3.connect(ROOT / "data" / "derived" / "cache.sqlite")
    for (e,) in db.execute("SELECT envelope FROM entries"):
        take(json.loads(e))
    missing = sorted(t for t in texts if i18n.stored_translation(t) is None)
    assert missing == []
    # a goal's topic ("Frost", "Ice Maker") is translated too, not left in English inside the Hindi goal
    half = sorted(t for t in texts if t.startswith("Follow these steps") and re.search(r"[A-Za-z]", i18n.stored_translation(t)))
    assert half == []


def test_stored_hindi_has_no_urls_and_keeps_menu_names():
    raw = (ROOT / "data" / "i18n" / "hi_output.json").read_text(encoding="utf-8")
    assert not re.search(r"https?:|www\.", raw)
    assert i18n.stored_translation("Select Picture Mode.") == "Picture Mode चुनें।"
    assert i18n.stored_translation("It will take you to Reset Sound") == "यह आपको Reset Sound पर ले जाएगा"


def test_local_llm_is_off_by_default_and_never_uses_a_network_address(monkeypatch):
    assert not local_llm.enabled()
    monkeypatch.setattr(local_llm, "URL", "https://api.example.com/v1")
    monkeypatch.setattr(local_llm, "GGUF", "")
    assert not local_llm.enabled()
    monkeypatch.setattr(local_llm, "URL", "http://127.0.0.1:11434/v1")
    assert local_llm.enabled()


def test_untranslated_text_falls_back_to_a_local_llm_then_to_english(monkeypatch):
    monkeypatch.setattr(local_llm, "enabled", lambda: True)
    monkeypatch.setattr(local_llm, "translate", lambda texts, lang: {t: "स्थानीय अनुवाद" for t in texts if t.startswith("Brand")})
    tr, counts = i18n.translate_texts(["Select Picture Mode.", "Brand new step text.", "Another unknown step."])
    assert tr["Brand new step text."] == "स्थानीय अनुवाद" and tr["Another unknown step."] == "Another unknown step."
    assert counts == {"stored": 1, "local_llm": 1, "untranslated": 1}


def test_api_language_field(client):
    assert client.post("/v1/troubleshoot", json={"query": "my TV has no sound", "lang": "fr"}).status_code == 422
    body = client.get("/v1/kb/search", params={"q": "टीवी में आवाज़ नहीं आ रही"}).json()
    assert body["input_lang"] == "hi" and body["query_en"] == "TV no sound" and body["device"] == "tv"
    assert body["results"][0]["id"] == "tv:no-sound" and DEVANAGARI.search(body["results"][0]["title_hi"])
