"""TV and washing machine knowledge packs (data/kb/*.json), the remote-control parse mode and the D4 dev set."""
import json
import re
from pathlib import Path

import pytest

from app import catalog, devices, kb, pipeline, validators
from app.enrich_rules import DEVICE_SYMPTOMS, SYMPTOMS
from app.extract_rules import extract, remote_tail, settings_path
from app.text import has_url, is_sentence_case

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted((ROOT / "data" / "kb").glob("*.json"))
D4 = json.loads((ROOT / "eval" / "datasets" / "d4_devices.json").read_text(encoding="utf-8"))


def _pack_articles():
    for p in PACKS:
        pack = json.loads(p.read_text(encoding="utf-8"))
        for a in pack["articles"]:
            yield p.stem, pack["group"], a


def test_every_symptom_title_meets_the_contract():
    """Goal titles come from these tuples: 2-3 words, sentence case (a 4-word title makes the gate drop the plan)."""
    for s in SYMPTOMS + [x for x, _ in DEVICE_SYMPTOMS]:
        assert 2 <= len(s[3].split()) <= 3 and is_sentence_case(s[3]), s[0]


def test_packs_are_well_formed():
    assert {p.stem for p in PACKS} >= {"tv", "washer", "refrigerator", "dishwasher", "microwave", "oven", "air_conditioner"}
    ids = set()
    for stem, group, a in _pack_articles():
        assert group in devices.registry().groups
        assert {"id", "title", "content", "source"} <= set(a), a.get("id")
        assert f"{stem}:{a['id']}" not in ids
        ids.add(f"{stem}:{a['id']}")
        assert not has_url(a["title"]) and not has_url(a["content"]), a["id"]
        assert a["content"].startswith("## "), a["id"]


@pytest.mark.parametrize("stem,group,article", list(_pack_articles()), ids=lambda x: x["id"] if isinstance(x, dict) else str(x))
def test_every_pack_article_answers_its_own_title(stem, group, article):
    """Self-consistency: the article's own title as a complaint gives a contract-valid plan from that article."""
    siis = {"title": article["title"], "content": article["content"]}
    env = pipeline.troubleshoot(article["title"], siis, use_cache=False, device=devices.get(stem).id if devices.get(stem) else None)
    assert validators.check_envelope(env) == []
    assert env["meta"]["device_group"] == group and env["response"]["contexts"], article["id"]


def test_remote_mode_reads_whole_menu_names_and_phone_mode_is_unchanged():
    s = "Go to Settings > All Settings > General & Privacy > Power and Energy Saving > Brightness Optimization, and turn it off."
    assert settings_path(s, remote=True) == ["All Settings", "General & Privacy", "Power and Energy Saving", "Brightness Optimization"]
    assert settings_path(s) == ["All Settings", "General & Privacy", "Power", "Brightness Optimization"]   # phone parsing as before
    assert settings_path("Go to Settings > All Settings > Connection > External Device Manager > Anynet+ (HDMI-CEC), and turn it on.",
                          remote=True)[-1] == "Anynet+"
    assert settings_path("Open Settings, select All Settings, select Picture, and then select Picture Mode.", remote=True) == \
        ["All Settings", "Picture", "Picture Mode"]
    assert remote_tail("Go to Settings > All Settings > Picture > Picture Mode, and set it to Standard.") == "Set it to Standard."
    ir, _ = extract("## Turn off Voice Guide\nGo to Settings > All Settings > General & Privacy > Accessibility > "
                    "Voice Guide Settings > Voice Guide, and turn it off.", remote=True)
    assert ir[0].steps[-1] == "Turn off Voice Guide." and not any(st.startswith("Tap") for st in ir[0].steps)


def test_tv_settings_steps_get_verbatim_tv_catalog_links():
    art = next(a for _, _, a in _pack_articles() if a["id"] == "screen-dims")
    env = pipeline.troubleshoot("the TV screen keeps getting darker by itself", {"title": art["title"], "content": art["content"]}, use_cache=False)
    cat = catalog.get()
    autos = [a for a in env["response"]["contexts"][0]["actions"] if a["category"] == "auto"]
    assert len(autos) >= 3
    for a in autos:
        link = a["stepGroups"][0]["actionableDeeplink"]
        entry = cat.by_uri.get(link["deeplink"])
        assert entry is not None and entry.group == "tv", a["actionName"]           # a real TV catalog entry
        assert link == cat.actionable(entry)                                        # copied verbatim
        assert all(not st.startswith("Tap") for st in a["stepGroups"][0]["steps"])  # remote wording


def test_error_code_in_complaint_picks_the_article_about_that_code():
    assert kb.search("washer showing error code UE")[0]["id"] == "washer:unbalanced"
    assert kb.search("my washer says dC")[0]["id"] == "washer:door-locked"
    assert kb.search("washer shows 4C")[0]["id"] == "washer:not-filling"


@pytest.mark.parametrize("case", D4["dev"], ids=lambda c: c["query"][:40])
def test_d4_dev_set(case):
    assert devices.detect(case["query"]).id == case["device"]
    top = kb.search(case["query"])[0]
    assert top["id"] == case["article"]
    env = pipeline.troubleshoot(case["query"], top["siis_response"], use_cache=False)
    assert validators.check_envelope(env) == []
    goal = env["response"]["contexts"][0]
    names = [a["actionName"] for a in goal["actions"]]
    for n in case["actions"]:
        assert n in names
    crit = [i for i, a in enumerate(goal["actions"]) if a["category"] == "critical"]
    assert crit == list(range(len(names) - len(crit), len(names)))                 # critical steps last
    for a in goal["actions"]:                                                       # no phone wording on other devices
        assert not re.search(r"(?i)\b(screen protector|charger|your device)\b", a["description"])
