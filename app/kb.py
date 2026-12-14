"""Knowledge-base article search (demo/UX helper, outside the Theme 02 contract).

When a user types a new complaint without a reference article, the UI can look up the most relevant
article in the knowledge base and then call /v1/troubleshoot with it, so the plan is still grounded in an
article. The /v1/troubleshoot contract itself is unchanged.

Articles come from two places, each tagged with a device group (see data/devices.json):
  * the official kit's SIIS articles (phones and tablets: group "mobile");
  * our own knowledge packs in data/kb/*.json (format in data/kb/README.md).
A search only looks at articles of the complaint's device group, so a fridge complaint never gets a phone article.
"""
import json
import os
import re
from functools import lru_cache

import numpy as np

from . import config, devices, embed, kit
from .enrich_rules import clean_query, symptoms_of
from .extract_rules import clean_siis

KB_DIR = config.ROOT / "data" / "kb"
# "Washing machine does not drain (error 5C, 5E or SE)" -> {"5C", "5E", "SE"}
_TITLE_CODES_RE = re.compile(r"\((?:error|code)s?\s+([^)]*)\)", re.IGNORECASE)
CODE_BONUS = 0.12          # the complaint names an error code that the article is about
SYMPTOM_BONUS = float(os.getenv("KB_SYMPTOM_BONUS", "0.08"))
# score = PHRASE_WEIGHT * best match among the title and the article's example phrasings + rest * match with the body
PHRASE_WEIGHT = float(os.getenv("KB_PHRASE_WEIGHT", "0.8"))
# the demo uses the best article without asking only above this score AND this lead over the next article
AUTO_SCORE = float(os.getenv("KB_AUTO_SCORE", "0.72"))
AUTO_MARGIN = float(os.getenv("KB_AUTO_MARGIN", "0.01"))
# appliances and TVs: an article whose problem (symptom) the complaint does not name is used without asking only above
# this score. Packs have a handful of articles that all talk about the same device, so a question no article covers
# ("how do I set the clock on my oven") still scores high against all of them.
AUTO_NO_SYMPTOM = float(os.getenv("KB_AUTO_NO_SYMPTOM", "0.82"))
KIT_PHRASINGS = KB_DIR / "extra" / "kit_phrasings.json"


def _title_codes(title: str) -> set:
    m = _TITLE_CODES_RE.search(title)
    return {c.upper() for c in re.split(r",\s*|\s+or\s+|\s+and\s+", m.group(1)) if c.strip()} if m else set()


def _pack_articles() -> list[dict]:
    """Articles from data/kb/*.json: {"group": "washer", "articles": [{"id", "title", "content", "source"?}]}."""
    out = []
    known = set(devices.registry().groups)
    for path in sorted(KB_DIR.glob("*.json")):
        pack = json.loads(path.read_text(encoding="utf-8"))
        group = pack["group"]
        if group not in known:
            raise ValueError(f"{path.name}: unknown device group {group!r}")
        for a in pack["articles"]:
            out.append({"id": f"{path.stem}:{a['id']}", "group": group, "source": a.get("source"), "phrasings": a.get("phrasings", []),
                        "siis_response": {"title": a["title"], "content": a["content"]}})
    return out


@lru_cache(maxsize=1)
def _index():
    arts, seen = [], set()
    kit_phr = json.loads(KIT_PHRASINGS.read_text(encoding="utf-8")) if KIT_PHRASINGS.exists() else {}
    for row in kit.siis_rows():
        s = row["siis_response"]
        if s["content"] in seen:
            continue
        seen.add(s["content"])
        arts.append({"id": row["id"], "group": devices.MOBILE, "source": "kit", "phrasings": kit_phr.get(row["id"], []), "siis_response": s})
    arts.extend(_pack_articles())
    for a in arts:
        s = a["siis_response"]
        a["title"] = s["title"]
        # our own packs name the problem precisely in the title; the body mentions related parts ("drain hose" in a
        # leak article) that would tag the wrong symptom. Kit articles keep the original title + body tagging.
        text = s["title"] if a["source"] != "kit" else s["title"] + " " + clean_siis(s["content"])[:1500]
        a["symptoms"] = {x[0] for x in symptoms_of(text, a["group"])}
        a["codes"] = _title_codes(s["title"])
    body = embed.embed([f"{a['title']}. {clean_siis(a['siis_response']['content'])[:600]}" for a in arts])
    # one vector per short text that says what the article is about: its title and its example phrasings
    texts, owner = [], []
    for i, a in enumerate(arts):
        for t in [a["title"], *a["phrasings"]]:
            texts.append(t)
            owner.append(i)
    return arts, {"body": body, "phr": embed.embed(texts), "owner": np.array(owner)}


def article_counts() -> dict:
    counts: dict = {}
    for a in _index()[0]:
        counts[a["group"]] = counts.get(a["group"], 0) + 1
    return counts


def search(query: str, k: int = 3, group: str | None = None) -> list[dict]:
    """Best articles for a complaint, among the articles of its device group (detected if not given)."""
    arts, vecs = _index()
    q = clean_query(query)
    group = group or devices.detect(q).group
    idx = [i for i, a in enumerate(arts) if a["group"] == group]
    if not idx:
        return []
    qv = embed.embed_one(q)
    best_phr = np.full(len(arts), -1.0)
    np.maximum.at(best_phr, vecs["owner"], vecs["phr"] @ qv)          # best title / phrasing match per article
    sims = PHRASE_WEIGHT * best_phr[idx] + (1 - PHRASE_WEIGHT) * (vecs["body"][idx] @ qv)
    q_sym = {x[0] for x in symptoms_of(q, group)}
    q_tokens = {t.upper() for t in re.findall(r"\b[A-Za-z0-9]{2,3}\b", q)}
    # an article about the error code the user named is a candidate even if its wording is far from the complaint
    coded = [j for j, i in enumerate(idx) if arts[i]["codes"] & q_tokens]
    out = []
    for j in dict.fromkeys([*np.argsort(-sims)[: max(k, 5)].tolist(), *coded]):
        a = arts[idx[int(j)]]
        score = float(sims[j]) + (SYMPTOM_BONUS if q_sym & a["symptoms"] else 0.0)   # symptom agreement bonus
        score += CODE_BONUS if a["codes"] & q_tokens else 0.0
        out.append({"id": a["id"], "title": a["title"], "score": round(score, 3), "symptom_match": bool(q_sym & a["symptoms"]),
                    "group": a["group"], "siis_response": a["siis_response"]})
    out.sort(key=lambda r: -r["score"])
    if out:   # confident enough for the demo to use the article without asking
        lead = out[0]["score"] - (out[1]["score"] if len(out) > 1 else 0.0)
        named = out[0]["symptom_match"] or group == devices.MOBILE or out[0]["score"] >= AUTO_NO_SYMPTOM
        out[0]["confident"] = out[0]["score"] >= AUTO_SCORE and lead >= AUTO_MARGIN and named
        for r in out[1:]:
            r["confident"] = False
    return out[:k]
