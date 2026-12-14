"""Hindi / Hinglish evaluation (D5), offline, run the way the demo UI runs a complaint:
engine -> (no article and no cached plan) knowledge-base search -> engine with the best article (score >= 0.65).

Scores per complaint: device, article (where one is expected), "wrong-group advice" (a plan built from another
device group's article), answer language (meta.lang, English if absent), contract gate on the English plan.
D5 'heldout' is never tuned on: report it as it is.

    python eval/run_lang_eval.py [--out eval/runs/lang_eval.json]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
(ROOT / ".tmp").mkdir(exist_ok=True)
shutil.copy(ROOT / "data" / "derived" / "cache.sqlite", ROOT / ".tmp" / "lang_eval_cache.sqlite")   # never write the shipped cache
os.environ["CACHE_DB"] = str(ROOT / ".tmp" / "lang_eval_cache.sqlite")
os.environ["CACHE_WRITE"] = "0"
os.environ["LLM_API_KEY"] = ""          # offline: the point of this evaluation
if "--no-local-llm" in sys.argv:          # word lists and stored Hindi only
    os.environ["LOCAL_LLM_GGUF"] = os.environ["LOCAL_LLM_URL"] = ""

from app import devices, kb, pipeline, validators  # noqa: E402

KB_AUTO = 0.65


def english_part(env: dict) -> dict:
    """The contract-checked English envelope: a Hindi answer keeps the English plan under meta.english."""
    en = env.get("meta", {}).get("english")
    if not en:
        return env
    meta = {k: v for k, v in env["meta"].items() if k != "english"}
    return {"query": env["query"], "query_variations": en["query_variations"], "response": en["response"], "meta": meta}


def run_case(c: dict) -> dict:
    q = c["query"]
    env = pipeline.troubleshoot(q)
    art, src_score = None, None
    if env["meta"].get("fallback") == "no_siis_context":
        group = env["meta"].get("device_group") or devices.detect(q).group
        kq = env["meta"].get("query_en") or q
        res = kb.search(kq, group=group)
        if res and res[0].get("confident", res[0]["score"] >= KB_AUTO):   # what the demo does
            art, src_score = res[0], res[0]["score"]
            env = pipeline.troubleshoot(q, res[0]["siis_response"])
    ctx = env["response"]["contexts"]
    expected_group = devices.get(c["device"]).group
    scored = c["article"] is not None
    return {
        "query": q,
        "device": env["meta"].get("device"),
        "device_ok": env["meta"].get("device") == c["device"],
        "article": art["id"] if art else ("(cache)" if env["meta"].get("cache_hit") else None),
        "article_ok": ((art is not None and art["id"] == c["article"]) or (art is None and bool(ctx) and env["meta"].get("cache_hit")))
                      if scored else None,
        "no_plan_ok": None if scored else not ctx or env["meta"].get("device_group") == expected_group,
        "wrong_group": bool(art) and art["group"] != expected_group,
        "lang": env["meta"].get("lang", "en"),
        "translated_by": env["meta"].get("translated_by"),
        "lang_ok": env["meta"].get("lang", "en") == c["lang"],
        "gate_ok": validators.check_envelope(english_part(env)) == [],
        "title": ctx[0]["title"] if ctx else None,
        "first_step": ctx[0]["actions"][0]["stepGroups"][0]["steps"][0] if ctx and ctx[0]["actions"] else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "runs" / "lang_eval.json"))
    ap.add_argument("--no-local-llm", action="store_true", help="word lists and stored Hindi only")
    args = ap.parse_args()
    data = json.loads((ROOT / "eval" / "datasets" / "d5_hindi.json").read_text(encoding="utf-8"))
    from app import local_llm
    print("local LLM:", local_llm.name() if local_llm.enabled() else "off")
    out = {"local_llm": local_llm.name() if local_llm.enabled() else None}
    for name in ("dev", "heldout"):
        rows = [run_case(c) for c in data[name]]
        def pct(k):
            v = [r[k] for r in rows if r[k] is not None]
            return round(100 * sum(v) / len(v), 1) if v else None
        s = {k: pct(k) for k in ("device_ok", "article_ok", "wrong_group", "lang_ok", "gate_ok")}
        out[name] = {"n": len(rows), "summary_pct": s, "rows": rows}
        print(f"\nD5 {name} (N={len(rows)}): device {s['device_ok']}% · article {s['article_ok']}% · "
              f"wrong-group advice {s['wrong_group']}% · answer language {s['lang_ok']}% · contract gate {s['gate_ok']}%")
        for r in rows:
            if not r["device_ok"] or r["article_ok"] is False or r["wrong_group"] or not r["lang_ok"] or not r["gate_ok"]:
                print(f"  MISS {r['query']!r}: device={r['device']} article={r['article']} lang={r['lang']} gate={r['gate_ok']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
