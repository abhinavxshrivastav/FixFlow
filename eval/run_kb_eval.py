"""Knowledge-base article matching (what the demo does for a complaint with no article), offline.

For each complaint: Hindi / Hinglish -> English pivot, device group detected, kb.search() in that group.
  top1      the best article is an acceptable one
  top3      an acceptable article is among the best three
  auto_ok   top1 is right AND its score clears the demo's auto-use threshold (0.65)
  wrong_auto  a WRONG article clears the threshold (for complaints no article covers: any article): the worst case
Sets: D6 (free wording; 'heldout' never tuned on) plus the article labels of D4 and D5 as regression checks.

    python eval/run_kb_eval.py [--out eval/runs/kb_eval.json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LLM_API_KEY"] = ""
os.environ["LOCAL_LLM_GGUF"] = os.environ["LOCAL_LLM_URL"] = ""      # word lists only: reproducible

from app import devices, i18n, kb  # noqa: E402

KB_AUTO = 0.65


def _auto(top: dict) -> bool:
    """Would the demo use this article without asking? (the server's flag; older code: score >= 0.65)"""
    return top["confident"] if "confident" in top else top["score"] >= KB_AUTO


def sets() -> dict:
    ds = ROOT / "eval" / "datasets"
    d6 = json.loads((ds / "d6_free_wording.json").read_text(encoding="utf-8"))
    d4 = json.loads((ds / "d4_devices.json").read_text(encoding="utf-8"))
    d5 = json.loads((ds / "d5_hindi.json").read_text(encoding="utf-8"))
    d7 = json.loads((ds / "d7_appliances.json").read_text(encoding="utf-8"))
    d8 = json.loads((ds / "d8_oven_ac.json").read_text(encoding="utf-8"))
    one = lambda cases: [{"query": c["query"], "articles": [c["article"]] if c.get("article") else []} for c in cases]  # noqa: E731
    return {"D6 dev": d6["dev"], "D6 heldout": d6["heldout"],
            "D4 dev+heldout": one(d4["dev"] + d4["heldout"]), "D4c heldout": [c for c in one(d4["heldout_c"]) if c["articles"]],
            "D5 dev": one(d5["dev"]), "D5 heldout": one(d5["heldout"]),
            "D7 dev": d7["dev"], "D7 heldout": d7["heldout"],
            "D8 dev": d8["dev"], "D8 heldout": d8["heldout"]}


def run(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        q = c["query"]
        lang = i18n.detect_lang(q)
        q_en = i18n.understand(q, lang)[0] if lang != "en" else q
        dev = devices.detect(q_en)
        res = kb.search(q_en, k=3, group=dev.group)
        ids = [r["id"] for r in res]
        top = res[0] if res else None
        ok1 = bool(top) and top["id"] in c["articles"]
        rows.append({"query": q, "expected": c["articles"], "got": ids, "score": top["score"] if top else None,
                     "device_ok": dev.id == c["device"] if c.get("device") else None,
                     "top1": ok1 if c["articles"] else None, "top3": bool(set(ids) & set(c["articles"])) if c["articles"] else None,
                     "auto_ok": (ok1 and _auto(top)) if c["articles"] else None,
                     "wrong_auto": bool(top) and _auto(top) and not ok1})
    pct = lambda k: round(100 * sum(r[k] for r in rows if r[k] is not None) / max(1, sum(r[k] is not None for r in rows)), 1)  # noqa: E731
    return {"n": len(rows), "summary_pct": {k: pct(k) for k in ("top1", "top3", "auto_ok", "wrong_auto", "device_ok")}, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "runs" / "kb_eval.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    out = {}
    for name, cases in sets().items():
        r = out[name] = run(cases)
        s = r["summary_pct"]
        print(f"{name:16} N={r['n']:3}  top1 {s['top1']:5}%  top3 {s['top3']:5}%  auto-used & right {s['auto_ok']:5}%  "
              f"WRONG article auto-used {s['wrong_auto']:5}%" + (f"  device {s['device_ok']}%" if r["rows"][0]["device_ok"] is not None else ""))
        if not args.quiet and "heldout" not in name.split()[-1]:
            for row in r["rows"]:
                if row["top1"] is False or row["wrong_auto"] or row["auto_ok"] is False:
                    print(f"   {row['query'][:70]!r}: got {row['got'][:2]} {row['score']} want {row['expected'][:2]}")
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
