"""Device knowledge-pack evaluation (D4: TVs and washing machines).

For each complaint: is the device detected, does the knowledge-base search pick the expected pack article,
and does the engine build a contract-valid plan from it (offline rules mode, no cache)?
Prints a table and writes eval/runs/device_eval.json. D4 'heldout' and 'heldout_c' are never tuned on: report
them as they are. ('heldout' was used once to find the detection gaps fixed on 13-14 Dec, so 'heldout_c', written
before that fix, is the fair test of detection.) Where a case has no expected article (a phone complaint, or a
device with no pack yet) only the device and "wrong group" are scored: wrong group = advice taken from an article
of another device group, the failure that matters most.

    python eval/run_device_eval.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CACHE_DB"] = str(ROOT / ".tmp" / "device_eval_cache.sqlite")
os.environ["LLM_API_KEY"] = ""          # offline rules mode: reproducible, $0

from app import devices, kb, pipeline, validators  # noqa: E402


def run(cases: list[dict]) -> dict:
    rows = []
    for c in cases:
        dt = devices.detect(c["query"])
        res = kb.search(c["query"])
        top = res[0] if res else None
        env = pipeline.troubleshoot(c["query"], top["siis_response"], use_cache=False) if top else None
        names = [a["actionName"] for g in (env or {}).get("response", {}).get("contexts", []) for a in g["actions"]]
        scored = c.get("article") is not None
        rows.append({
            "query": c["query"],
            "device_ok": dt.id == c["device"],
            "article": top["id"] if top else None,
            "wrong_group": bool(top) and top["group"] != devices.get(c["device"]).group,
            "article_ok": (bool(top) and top["id"] == c["article"]) if scored else None,
            "plan": bool(names) if scored else None,
            "gate_ok": (env is not None and validators.check_envelope(env) == []) if scored else None,
            "actions_ok": all(n in names for n in c.get("actions", [])) if scored else None,
            "actions": names,
        })
    summary = {}
    for k in ("device_ok", "wrong_group", "article_ok", "plan", "gate_ok", "actions_ok"):
        vals = [r[k] for r in rows if r[k] is not None]
        summary[k] = round(100 * sum(vals) / len(vals), 1) if vals else None
    return {"n": len(rows), "n_with_article": sum(r["article_ok"] is not None for r in rows), "summary_pct": summary, "rows": rows}


def main() -> None:
    data = json.loads((ROOT / "eval" / "datasets" / "d4_devices.json").read_text(encoding="utf-8"))
    out = {name: run(data[name]) for name in ("dev", "heldout", "heldout_c") if name in data}
    for name, r in out.items():
        s = r["summary_pct"]
        print(f"\nD4 {name} (N={r['n']}, {r['n_with_article']} with an expected article): device {s['device_ok']}% · "
              f"wrong-group advice {s['wrong_group']}% · article {s['article_ok']}% · plan {s['plan']}% · "
              f"contract gate {s['gate_ok']}%" + (f" · expected actions {s['actions_ok']}%" if name == "dev" else ""))
        for row in r["rows"]:
            if not row["device_ok"] or row["wrong_group"] or False in (row["article_ok"], row["plan"], row["gate_ok"]):
                print(f"  MISS {row['query']!r}: device_ok={row['device_ok']} wrong_group={row['wrong_group']} "
                      f"article={row['article']} plan={row['plan']} gate={row['gate_ok']}")
    path = ROOT / "eval" / "runs" / "device_eval.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
