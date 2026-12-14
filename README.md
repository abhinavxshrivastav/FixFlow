# FixFlow — Smart Guided Troubleshooting Engine
**Samsung PRISM GenAI Hackathon 2026 (3rd Edition) · Theme 02 · Team SRMIST_QueueQueueing**

This is a Samsung PRISM 4.0 project, and we were in the top 12 all over India. We are now continuing this project on our own.

FixFlow turns a vague device complaint ("screen flickers and goes blank") into a clean, ordered troubleshooting plan:
- Every step is **grounded in the reference article**, and the code rejects any step the article doesn't support.
- Every Settings step carries a **one-tap deeplink copied exactly from the official catalog**.
- Plans are ordered from least to most disruptive, with restarts and resets always last.

Answers are pure JSON from a REST API. Repeat and paraphrased complaints are answered from a pre-validated cache in milliseconds, at $0.

## Submission
| | |
|---|---|
| Theme | **02 — Smart Guided Troubleshooting Engine** |
| Team | **SRMIST_QueueQueueing** (SRM Institute of Science and Technology): Abhinav Kumar (RA2411003010993, ak8045@srmist.edu.in, primary member) · Abhishek Verma (RA2411003012011, av8372@srmist.edu.in) · Ayushi Paul (RA2411003010997, ap1547@srmist.edu.in) · Ketki Gonnade (RA2411003010739, kg0184@srmist.edu.in) |
| Presentation | [`docs/SRMIST_QueueQueueing.pptx`](docs/SRMIST_QueueQueueing.pptx) · [`docs/SRMIST_QueueQueueing.pdf`](docs/SRMIST_QueueQueueing.pdf) |
| Demo video (≤ 5 min) | [Google Drive folder](https://drive.google.com/drive/folders/1ATDX614AjhvJfmq3afcTFr0g-L0GjvHL?usp=drive_link) |
| Metrics / per-line output | [`metrics.md`](metrics.md) · [`results.jsonl`](results.jsonl) |
| AI usage disclosure | [`docs/SRMIST_QueueQueueing_AI_Disclosure_Completed.docx`](docs/SRMIST_QueueQueueing_AI_Disclosure_Completed.docx) |
| Release tag | `PRISM_GENAI_HACKATHON_Y2026` |

## Quickstart (Docker, no API key needed)
```bash
docker compose up --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/v1/troubleshoot -H "content-type: application/json" \
     -d '{"query": "The touch doesn'"'"'t work on certain parts of the screen."}'
```
Open **http://localhost:8000** for the demo UI (phone view + engine view) or **/docs** for the API docs.

The image bakes in the embedding model and ships the pre-validated plan cache, so it needs no downloads at runtime. To enable the LLM cold path, copy `.env.example` to `.env` and set `LLM_API_KEY` (Google AI Studio / Gemini). Without a key, the engine runs its offline rules pipeline.

## Quickstart (local, Python 3.12)
```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_index.py
uvicorn app.main:app --port 8000                    # Windows: .venv\Scripts\python -m uvicorn app.main:app --port 8000
```

## Using the demo UI (http://localhost:8000)
- **Left, phone view:** type or speak a complaint (or pick one of the 20 official complaints) and press **Find fix**.
  - The plan appears as cards, least disruptive first.
  - **Open** applies a Settings step (simulated), and **Verify** checks it with the step's validation deeplink.
  - Restart and reset steps ask for confirmation.
  - **Start guided fix** walks one step at a time ("Fixed?" / "Next step").
- **Right, engine view:** which path answered (cache, LLM or rules), latency, cost, deeplinks, contract gate, and the raw JSON.
- **New complaint, no article:** the API answers only from the pre-validated cache, as the contract requires. If nothing matches, the UI searches the knowledge base (the official kit's articles, via `/v1/kb/search`) and runs the full grounded pipeline on the best article.
  - A strong match (65% or more) is used automatically.
  - Otherwise the two closest articles are offered as buttons, and the UI never invents a plan.
- **Voice (🎤):** needs **Chrome or Edge**, internet (the browser's speech service) and microphone permission. Any problem (blocked mic, no microphone, service unreachable) is shown under the input box.
- **Demo links:**
  - `/?sample=18&verify=1`: touch lag, with Open → Verify done automatically
  - `/?sample=5`: an article that doesn't fit, so `no_match`
  - `/?sample=16`: three complaints in one line

### Try typing these complaints
| Complaint | What happens |
|---|---|
| `touch screen is laggy and slow to respond` | Cache hit: **Enable Touch Sensitivity** and **Open Navigation Bar Settings**, both with catalog deeplinks, then checks and restart/safe mode last |
| `touchscreen not working in some areas` | Cache hit: the same touchscreen plan from a differently worded complaint |
| `my display is completely dark and nothing shows` | Cache hit: check damage → charge → power on → contact support → force restart (critical, last) |
| `phone screen is black but it still rings` | Cache hit: black-screen plan (damage check → charge → power on → support → force restart last) |
| `screen got cracked after I dropped my phone` | Cache hit: a single support action with the article's repair options, no invented settings steps |
| `gmail app shows a blank screen when I open an email` | Cache hit: Wi-Fi and app-storage settings (deeplinks), then Safe mode |
| `can't transfer data to my new tablet, the qr code won't scan` | Cache hit: open the Data Transfer app (steps from the transfer article) |
| `the screen doesn't rotate when I turn my phone sideways` | New complaint: the knowledge base finds the rotation article (90% match) → orientation settings, test app rotation, support |
| `how do I mirror my phone screen to my TV` | New complaint: matched to the screen-mirroring article (74%) → Smart View steps |
| `my battery drains really fast` | Honest limit: the kit has no battery article, so the UI shows the closest articles instead of inventing a fix |

With an LLM key in `.env`, new complaints go through Gemini (the rules path answers if it is unavailable), so the wording of the steps can differ slightly from the table.

**Testing tip:** every new plan is written into `data/derived/cache.sqlite`. To keep the shipped cache clean while testing, set `CACHE_WRITE=0` in `.env`, or restore that file before committing.

## API (Theme 02 contract)
`POST /v1/troubleshoot`
```json
{ "query": "phone swipe gestures wrong direction after app install",
  "siis_response": "<optional reference text>  — or the kit's {\"title\": ..., \"content\": ...} object" }
```
Returns `{query, query_variations[8-10], response: {contexts: [Goal]}, meta: {latency_ms, cache_hit, model, cost_usd, fallback?}}`. The `response` validates against the official `schema.py`, imported unchanged.
- The reference text has no viable fix → `contexts: []`, `meta.fallback: "no_match"` (nothing is invented).
- No reference text and no cache hit → `contexts: []`, `meta.fallback: "no_siis_context"`.
- Errors are still JSON envelopes (`invalid_request`, `internal_error`).
- `?debug=true` adds a decision trace (cache similarity, LLM usage, dropped unsupported steps, relevance scores).

`GET /health` → `{"status": "ok"}` once the index, model and cache are loaded (503 before that).

Demo helpers (outside the Theme 02 contract, used by the UI): `GET /v1/samples` (the 20 official complaints with their articles) and `GET /v1/kb/search?q=…` (best-matching knowledge-base articles for a complaint).

**Devices (new, beyond the hackathon):** FixFlow is being extended from phones to every Samsung device (TVs, refrigerators, washers, ovens and more). Each complaint is tagged with a device type from [`data/devices.json`](data/devices.json), detected from the text or passed as `"device": "washer"` in the request body. Plans, cached answers, catalog actions and knowledge-base articles never mix between device groups, so a washer complaint never gets a phone fix. Responses report `meta.device` and `meta.device_group`, and `GET /v1/devices` lists the supported types. Phones and tablets behave exactly as in the hackathon submission.

The first knowledge packs cover **TVs** (no sound, dimming screen, no signal, HDMI-CEC control, Wi-Fi, picture, Voice Guide, power) and **washing machines** (not draining, not filling, shaking, door locked, smells, leaks, won't start, with error codes such as 4C, 5E, UE and dC), **fridges** (not cooling incl. Cooling Off mode, too cold, noise, leaks, ice maker, frost, door alarm, smell), **dishwashers** (not cleaning, not drying, not draining, not filling, leaking, won't start, smell, with codes 5C/5E, 4C/4E, LC/LE) **microwaves** (not heating incl. demo mode, uneven heating, turntable, sparks, won't start), **ovens and cooktops** (not heating incl. demo mode, uneven cooking, control lock, door locked after self-clean, smoke or smell, induction pan not detected) and **air conditioners** (not cooling, leaking, won't turn on, remote, smell, noise) in [`data/kb/`](data/kb/). Appliance steps are manual (the catalog has no appliance screens to open), and every article lists the support page it was written from; a few are still marked "NOT YET VERIFIED". TV settings steps link to the official catalog's TV actions. Run `python eval/run_device_eval.py` for the device evaluation. On 20 held-out complaints written before the device-detection fix, it picks the right device for all 20 (11 before the fix) and never gives advice from another device's articles. When a complaint names no device ("it keeps beeping"), the demo asks which device it is about instead of guessing, and every response says how the device was found (`meta.device_source`).

**Freely worded complaints.** Every knowledge-base article has a few example phrasings in everyday words, so "when I put my finger on the screen nothing happens" finds the touchscreen article. The demo uses an article on its own only when the match is clearly the best (`confident` in `/v1/kb/search`), and for appliances and TVs only when the complaint names the article's problem (or the match is very close); otherwise it shows the closest articles to choose from. Run `python eval/run_kb_eval.py`: on 30 held-out freely worded complaints, the right article came first 93% of the time (75% before) and a wrong article was used automatically 3% of the time (23% before).

**Hindi and Hinglish, offline.** Complaints can be written (or spoken) in English, Hindi or Hinglish: "वॉशिंग मशीन से पानी नहीं निकल रहा", "TV mein awaaz nahi aa rahi". A stored word list turns them into English for the engine, and the answer comes back in Hindi from stored translations (pass `"lang": "hi"` or `"en"` to choose; by default Hindi script gets a Hindi answer and everything else English). No network is needed. An optional local LLM (a GGUF model via `llama-cpp-python`, or Ollama on localhost) covers text that has no stored translation; every line it writes is translated back and dropped if the meaning changed, so a wrong Hindi line is shown in English instead. Setup: `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`, put a GGUF model (we use Llama 3.2 3B Instruct, Q4_K_M, about 2 GB) in `models_cache/llm/`, and set `LOCAL_LLM_GGUF` in `.env`. Run `python eval/run_lang_eval.py`: on 20 held-out Hindi/Hinglish complaints written before the feature, the right device rose from 65% to 90% and the right article from 39% to 89%.

*FixFlow is an independent student project. It is not affiliated with or endorsed by Samsung.*

Windows PowerShell example:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/troubleshoot -ContentType "application/json" -Body '{"query": "touch screen is laggy and slow to respond"}' | ConvertTo-Json -Depth 10
```

## How it works
![FixFlow architecture](docs/img/architecture.png)

```
complaint (+ reference article)
 → [3] fast-path cache: L1 exact/semantic on the query, L2 on the normalised complaint; symptom guard; $0, ~30 ms
 → [0] enrichment: normalised technical query + 8–10 variations (LLM, rules fallback), multi-complaint split
 → [1] grounded extraction: LLM reads the article as numbered sentences; every step must cite them,
       and code drops steps whose content is not in the cited sentences (rules parser if no LLM)
 → [2] deeplink mapping: Settings Feature Graph over 578 entries, hybrid BM25 + dense search on descriptions
       (never the masked URI), action-aware (on/off/view/adjust) and depth-aware (exact screen, not parent menu)
 → contract gate: casing, "It will" 5–7 words, no URLs, verbatim catalog links, manual has no link,
       critical last, official schema validation
 → [4] JSON envelope; plan stored in the cache (trust tiers: auto / provisional)
```
- **LLM:** Gemini (auto-picks the newest Flash-Lite, with fallback across models, retry with backoff and a time budget). If every model is unavailable, the offline rules path answers, so requests never fail.
- **Deterministic:** temperature 0 with a fixed seed; the cache returns the identical plan for identical or same-meaning complaints.

## Results
| Metric (target) | D1 official (shipped) | D2b final held-out | Notes |
|---|---|---|---|
| Schema-valid / rule compliance / URL leaks (≥99% / ≥95% / 0) | 100% / 100% / 0 | 100% / 100% / 0 | D2 dev set also 100% / 100% / 0 |
| Auto actions with a valid catalog deeplink (≥90%) | 100% | 100% | links copied verbatim from the catalog |
| Step accuracy, gold proxy (0–3) | 2.60 | 2.73 | was 2.20 on D1 before the 3 Oct round |
| Step accuracy, LLM judge (0–3) | 1.94 | 2.06 | Gemini Flash judge, never sees the gold labels |
| Deeplink relevance (0–2) / precision | 2.00 / 100% | 1.82 / 91% | |
| Abstention accuracy | 95% | 90% | `no_match` only when the article doesn't fit |

| Cache and cost | Measured |
|---|---|
| Unseen paraphrases, D3b (24 held-out) | 91.7% hit, 87.5% same-article plan, 0 false hits of 10 |
| Final unseen paraphrases, D3c (16, never tuned on) | 75% hit, 62.5% same-article plan, 0 false hits of 10 (below the 80% target, see limitations) |
| Latency P95 | exact hit 1 ms · paraphrase hit 82 ms · cold path 6.6 s with Gemini (8 s budget) |
| Cost | $0 per cache hit · ≈ $0.0005 per LLM-served cold query |

**Deeplink ablation** (same extraction, only the mapper changes, D1 + D2 on gold):

| Mapper | Deeplink relevance (0–2) | Precision | Cost per query |
|---|---|---|---|
| Full-LLM mapping | 1.76 | 75% | $0.00125 |
| **Hybrid BM25 + dense (ours)** | **1.88** | **100%** | $0 |
| Pure keyword rules | 1.29 | 58% | $0 |

Full report: [`metrics.md`](metrics.md) (Appendix-C template: gates, accuracy, latency, cost, ablation, limitations). Offline rules-only run: [`metrics_offline.md`](metrics_offline.md). Per-line output: [`results.jsonl`](results.jsonl).
```bash
python scripts/warm_cache.py --llm-budget 60   # compile the official lines into the cache (LLM, batch)
python scripts/gen_results.py                  # results.jsonl, one line per input.txt line
python eval/run_eval.py                        # metrics.md   (--offline for rules-only)
python eval/ablation.py                        # 3-way deeplink-mapping ablation (--skip-llm keeps the last LLM baseline)
python eval/llm_judge.py                       # LLM-as-judge step accuracy (--compare A.sqlite B.sqlite for two caches)
python -m pytest -q                            # contract, API and LLM-path tests (hermetic)
```

## Repository layout
`app/` engine (`kb.py` = knowledge-base article search for the UI) · `ui/` demo · `starter_kit/Theme 2/` official kit (unchanged) · `data/derived/` index + pre-validated cache · `scripts/` build / warm / results / labelling · `eval/` datasets, gold labels, harness, ablation · `data/devices.json` device registry, `data/kb/` knowledge packs, `data/i18n/` Hindi word lists and stored Hindi answers · `tests/` (188) · `docs/` deck (PPTX + PDF, built on the official template by `docs/deck_src/`), pitch script (`docs/PITCH.md`), UI screenshot, architecture diagram (`docs/img/architecture.svg`) · `Dockerfile`, `docker-compose.yml`

## Notes
- `starter_kit/Theme 2/` is the official Theme 2 kit (brand-neutral: `voiceassist://` deeplinks, TechCorp/Nexa names). See `starter_kit/SOURCE.md`.
- `sample_output.json` has descriptions of 8 and 12 words. We follow the spec's rule of exactly 5–7 words starting with "It will".
- The contract says critical actions come last, so service-centre escalation is listed before restarts and resets.
