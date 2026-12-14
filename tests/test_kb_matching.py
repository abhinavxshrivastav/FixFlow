"""Knowledge-base matching for freely worded complaints: example phrasings, the 'confident' flag the demo uses
to pick an article without asking, and the D6 dev set (D6 held-out is never used here or tuned on)."""
import json
import re
import sys
from pathlib import Path

from app import kb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))


def test_every_article_has_example_phrasings_without_urls():
    arts = kb._index()[0]
    assert arts and all(len(a["phrasings"]) >= 5 for a in arts), [a["id"] for a in arts if len(a["phrasings"]) < 5]
    raw = (ROOT / "data" / "kb" / "extra" / "kit_phrasings.json").read_text(encoding="utf-8")
    assert not re.search(r"https?:|www\.", raw)


def test_only_the_best_result_can_be_confident():
    res = kb.search("water stays in the drum after the cycle", group="washer")
    assert res[0]["id"] == "washer:not-draining" and res[0]["confident"]
    assert not any(r["confident"] for r in res[1:])


def test_free_wording_finds_the_right_article():
    assert kb.search("when I put my finger on the screen nothing happens", group="mobile")[0]["id"] in {"row_21", "row_9", "row_3"}
    assert kb.search("faces on TV look orange and grainy", group="tv")[0]["id"] == "tv:picture-quality"


def test_problems_no_article_covers_are_not_matched_confidently():
    for q, g in [("my phone battery drops 30 percent in an hour", "mobile"), ("the TV remote's batteries die every week", "tv"),
                 ("the washer leaves white powder marks on dark clothes", "washer")]:
        assert not kb.search(q, group=g)[0]["confident"], q


def test_d6_dev_set():
    import run_kb_eval as ev
    s = ev.run(ev.sets()["D6 dev"])["summary_pct"]
    assert s["top1"] >= 90 and s["wrong_auto"] == 0, s


def test_d7_appliance_dev_set():
    """Fridge, dishwasher and microwave packs (D7 held-out is never used here or tuned on)."""
    import run_kb_eval as ev
    s = ev.run(ev.sets()["D7 dev"])["summary_pct"]
    assert s["device_ok"] == 100 and s["top1"] >= 90, s


def test_appliance_complaints_get_appliance_symptoms_not_phone_ones():
    from app.enrich_rules import symptoms_of
    assert symptoms_of("Fridge or freezer is not cold enough", "refrigerator")[0][0] == "not_cooling"   # not the phone "freezing"
    assert symptoms_of("food is freezing in the fridge", "refrigerator")[0][0] == "too_cold"
    assert symptoms_of("my phone keeps freezing")[0][0] == "slow"                                   # phones unchanged


def test_d8_oven_and_ac_dev_set():
    """Oven and air conditioner packs (D8 held-out is never used here or tuned on)."""
    import run_kb_eval as ev
    s = ev.run(ev.sets()["D8 dev"])["summary_pct"]
    assert s["device_ok"] == 100 and s["top1"] >= 90 and s["wrong_auto"] == 0, s


def test_appliance_question_no_article_covers_asks_first():
    """A pack's few articles all talk about the same device, so they all score high for a question none of them
    covers; without a matching problem (symptom) the best one is not used without asking."""
    top = kb.search("how do I set the clock on my oven", group="oven")[0]
    assert not top["symptom_match"] and not top["confident"]
    assert kb.search("my oven won't heat up at all", group="oven")[0]["confident"]
