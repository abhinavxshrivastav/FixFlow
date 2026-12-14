"""Device types as a first-class field: detection, group isolation (catalog, cache, knowledge base) and
device-aware wording. Phone/tablet behaviour must stay exactly as the Theme 02 engine had it."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import catalog, devices, kb, kit, pipeline, validators
from app.compile import CRITICAL_DESC, CRITICAL_NAME, critical_text
from app.enrich_rules import enrich, symptoms_of
from app.main import app

ROOT = Path(__file__).resolve().parents[1]

WASHER_ARTICLE = {"title": "Washing machine does not drain", "content": (
    "## Check the drain hose\nMake sure the drain hose is not kinked or blocked.\n"
    "## Clean the drain filter\nOpen the filter cover at the bottom front of the washer. "
    "Turn the drain filter counterclockwise to remove it. Rinse the filter under running water.\n"
    "## Restart the washer\nTurn the washer off, unplug it for one minute, and then turn it back on.\n"
    "## Contact customer support\nIf the washer still does not drain, contact customer support to arrange a repair.")}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _all_kit_and_eval_complaints() -> list[str]:
    qs = list(kit.input_queries()) + [r["original_query"] for r in kit.siis_rows()]

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("query", "text") and isinstance(v, str):
                    qs.append(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                qs.append(v) if isinstance(v, str) else walk(v)

    for p in sorted((ROOT / "eval" / "datasets").glob("*.json")):
        if p.name.startswith(("d1", "d2", "d3")):  # the hackathon (phone) data; d4+ are our own multi-device sets
            walk(json.loads(p.read_text(encoding="utf-8")))
    return qs


def test_registry_is_consistent_and_defaults_to_phone():
    reg = devices.registry()
    assert devices.default().id == "phone" and devices.default().is_mobile
    assert {d.group for d in devices.all_devices()} <= set(reg.groups)
    assert {"phone", "tablet", "tv", "washer", "refrigerator", "oven", "microwave"} <= set(reg.devices)


def test_every_kit_and_eval_complaint_stays_in_the_mobile_group():
    """The Theme 02 data is all phones/tablets (earbuds and watches pair with the phone): nothing may be rerouted."""
    qs = _all_kit_and_eval_complaints()
    assert len(qs) > 150
    rerouted = [(q, devices.detect(q).id) for q in qs if not devices.detect(q).is_mobile]
    assert rerouted == []


@pytest.mark.parametrize("query,expected", [
    ("my washing machine shows error 4C", "washer"),
    ("the dishwasher won't drain", "dishwasher"),
    ("fridge is not cooling at all", "refrigerator"),
    ("My Samsung QLED has no sound", "tv"),
    ("Netflix keeps buffering on my TV", "tv"),
    ("AC is leaking water", "air_conditioner"),
    ("my microwave sparks when I heat food", "microwave"),
    ("phone keeps disconnecting from the TV", "phone"),               # first device named wins
    ("how do I mirror my phone screen to my TV", "phone"),
    ("my bluetooth earbuds won't connect to the phone", "earbuds"),   # companion: still the mobile group
    ("screen flickers when I open the camera", "phone"),             # no device named -> default
])
def test_device_detection(query, expected):
    assert devices.detect(query).id == expected


def test_explicit_device_wins_over_detection():
    assert devices.resolve("water stays in the drum after the cycle", "washer").id == "washer"
    assert devices.resolve("it stops halfway and shows a blinking light").id == "phone"   # no clue -> default
    assert devices.resolve("my phone is slow", "TV").id == "tv"        # ids are case-insensitive
    assert devices.resolve("my phone is slow", "toaster").id == "phone"  # unknown id -> detection


def test_catalog_is_split_by_device_group_and_phone_set_is_unchanged():
    cat = catalog.get()
    old_phone_ids = {r["id"] for r in kit.deeplinks()
                     if r.get("id") != "DL-DUMMY" and not r["deeplink"].endswith("://dummy_positive")
                     and not catalog.APPLIANCE_RE.search(r.get("description", "") + " " + r.get("message", ""))}
    assert {e.id for e in cat.searchable} == old_phone_ids
    assert cat.has_group("mobile") and cat.has_group("tv") and not cat.has_group("washer")
    tv = cat.match("Auto Screen Dim", "off", "General", group="tv")
    assert tv.accepted and tv.entry.group == "tv"
    phone = cat.match("Auto Screen Dim", "off", "General")
    assert phone.entry is None or phone.entry.group == "mobile"
    assert cat.match("Drain filter", "view", group="washer").entry is None


def test_symptoms_of_other_devices_never_apply_to_phones():
    assert "not_draining" in {s[0] for s in symptoms_of("the water won't drain", "washer")}
    assert "not_draining" not in {s[0] for s in symptoms_of("the water won't drain")}
    assert symptoms_of("screen flickers", "mobile") == symptoms_of("screen flickers")
    e = enrich("my washing machine won't drain")
    assert e.device_type.id == "washer" and e.device == "washing machine" and e.topic == "Drainage"
    assert "smartphone" not in e.canonical


def test_phone_critical_wording_is_unchanged_and_other_devices_get_their_own():
    phone = devices.get("phone")
    for kind in CRITICAL_NAME:
        assert critical_text(kind, phone) == (CRITICAL_NAME[kind], CRITICAL_DESC[kind])
    assert critical_text("restart", devices.get("washer"))[0] == "Power Cycle Your Washer"
    assert critical_text("restart", devices.get("tv"))[0] == "Restart Your TV"


def test_cache_never_crosses_device_groups():
    c = pipeline.get_cache()
    q = "it stopped working and the display shows nothing at all"
    c.store(q, None, {"tag": "phone-plan"}, ["display shows nothing", "blank display"], ["black_screen"], group="mobile")
    assert c.lookup(q, None)[0] == {"tag": "phone-plan"}
    hit, how, _ = c.lookup(q, None, group="washer")
    assert hit is None and how == "miss"
    hit, _, _ = c.lookup("the display shows nothing at all and it stopped working", None, group="washer")
    assert hit is None


def test_washer_plan_end_to_end():
    env = pipeline.troubleshoot("my washing machine won't drain, water stays in the drum", WASHER_ARTICLE, use_cache=False)
    assert validators.check_envelope(env) == []
    assert env["meta"]["device"] == "washer" and env["meta"]["device_group"] == "washer"
    goal = env["response"]["contexts"][0]
    names = [a["actionName"] for a in goal["actions"]]
    assert names[-1] == "Power Cycle Your Washer" and goal["actions"][-1]["category"] == "critical"
    assert "Clean the Drain Filter" in names
    for a in goal["actions"]:
        sg = a["stepGroups"][0]
        assert sg["actionableDeeplink"] is None or a["category"] == "critical"   # no washer catalog: no Settings links
        assert "screen" not in a["description"].lower() and "device" not in a["description"].lower()
    filt = next(a for a in goal["actions"] if a["actionName"] == "Clean the Drain Filter")
    assert "Rinse the filter under running water." in filt["stepGroups"][0]["steps"]


def test_api_device_field_and_devices_endpoint(client):
    bad = client.post("/v1/troubleshoot", json={"query": "water stays in the drum", "device": "toaster"})
    assert bad.status_code == 422 and bad.json()["meta"]["fallback"] == "invalid_request"
    ok = client.post("/v1/troubleshoot", json={"query": "water stays in the drum", "device": "washer"}).json()
    assert ok["meta"]["device"] == "washer" and ok["meta"]["fallback"] == "no_siis_context"
    listing = client.get("/v1/devices").json()
    by_id = {d["id"]: d for d in listing["devices"]}
    assert listing["default"] == "phone"
    assert by_id["phone"]["articles"] > 0 and by_id["tv"]["has_actions"] and not by_id["washer"]["has_actions"]


def test_knowledge_base_only_returns_articles_of_the_device_group(client):
    assert kb.search("my tumble dryer won't heat up") == []               # no dryer pack yet
    fridge = kb.search("my fridge is not cooling and the freezer is warm")
    assert fridge and all(r["group"] == "refrigerator" for r in fridge)
    phone = kb.search("the screen doesn't rotate when I turn my phone sideways")
    assert phone and all(r["group"] == "mobile" for r in phone)
    body = client.get("/v1/kb/search", params={"q": "my washing machine won't drain"}).json()
    assert body["device"] == "washer" and body["results"] and all(r["group"] == "washer" for r in body["results"])


# --- detection when the complaint does not name the device plainly (13-14 Dec) ---

@pytest.mark.parametrize("query,expected,source", [
    ("my laundry smells bad after washing", "washer", "hint"),
    ("the drum won't turn at all", "washer", "hint"),
    ("channels keep disappearing and the antenna scan finds nothing", "tv", "hint"),
    ("dishes come out dirty and still wet", "dishwasher", "hint"),
    ("ice cream is soft and the freezer feels warm", "refrigerator", "named"),
    ("netflix says no internet on the TV but my phone works fine", "tv", "named"),
    ("my phone is fine but the earbuds keep cutting out", "earbuds", "named"),
    ("my TV works fine but the phone won't cast to it", "phone", "named"),
    ("the TV remote won't turn my sound bar on", "soundbar", "named"),
    ("phone keeps disconnecting from the TV", "phone", "named"),
    ("my screen is frozen", "phone", "default"),
    ("the loading icon keeps spinning", "phone", "default"),
])
def test_detection_with_hints_and_working_devices(query, expected, source):
    dt, src = devices.detect_with_source(query)
    assert (dt.id, src) == (expected, source)


def test_explicit_device_is_reported_as_explicit():
    assert devices.resolve_with_source("it keeps beeping", "oven")[1] == "explicit"


def test_device_taken_from_the_article_only_when_the_complaint_gives_no_clue():
    washer_title = "Washing machine shakes, is noisy or won't spin (error UE or UB)"
    assert devices.resolve_with_article("it keeps beeping", None, washer_title) == (devices.get("washer"), "article")
    # a named device or a hint word in the complaint still wins
    assert devices.resolve_with_article("my phone keeps beeping", None, washer_title)[0].id == "phone"
    assert devices.resolve_with_article("the antenna keeps beeping", None, washer_title)[0].id == "tv"
    # a TV after a preposition is not the article's subject ("Screen mirroring to your TV" is a phone article)
    assert devices.resolve_with_article("it keeps beeping", None, "Screen mirroring to your TechCorp TV")[1] == "default"


def test_no_kit_article_moves_a_complaint_off_the_phone_and_every_pack_article_names_its_device():
    arts = kb._index()["articles"] if isinstance(kb._index(), dict) else kb._index()[0]
    for a in arts:
        dt, src = devices.resolve_with_article("it keeps beeping", None, a["title"])
        if a["group"] == "mobile":
            assert src == "default", a["title"]
        else:
            assert (dt.group, src) == (a["group"], "article"), a["title"]


def test_article_title_fallback_stops_at_punctuation():
    e = enrich("it keeps beeping", "Washing machine shakes, is noisy or won't spin (error UE or UB)", devices.get("washer"))
    assert e.title and "," not in e.title and len(e.title.split()) <= 3


def test_api_reports_how_the_device_was_found(client):
    def src(body):
        return client.post("/v1/troubleshoot", json=body).json()["meta"]["device_source"]
    assert src({"query": "my laundry smells bad"}) == "hint"
    assert src({"query": "my washing machine smells bad"}) == "named"
    assert src({"query": "it smells bad", "device": "washer"}) == "explicit"
    assert src({"query": "it keeps beeping"}) == "default"
    assert client.get("/v1/kb/search", params={"q": "my laundry smells bad"}).json()["device_source"] == "hint"
