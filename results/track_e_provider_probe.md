# Track E — provider fabricate-vs-hedge probe (standard prompt)

Quick probes (6 SQuAD unanswerable/answerable items, standard prompt) run 2026-12-19
to find a confident *fabricator* at scale to pair against command-a (whose n=200 is
blocked by a Cohere trial-key cap). Finding: on this SQuAD-style unanswerable set
(gold removed, tempting distractor left), **most instruction-tuned models correctly
abstain** — fabrication is *system-specific*, not universal.

| model (provider) | unanswerable → abstain | unanswerable → fabricate | verdict |
|---|---|---|---|
| command-a-03-2025 (Cohere) | 0.00 | **1.00** | **fabricator** (headline; n=20, trial-key capped) |
| gemini-3.5-flash-lite (Google) | **1.00** (n=200) | 0.00 | hedger |
| qwen/qwen3.8-27b (Groq) | **1.00** | 0.00 | hedger |
| openai/gpt-oss-120b (Groq) | **1.00** | 0.00 | hedger |
| openai/gpt-4o-mini (GitHub) | — | — | inconclusive (endpoint returned empty/non-JSON under rate limit; not viable at scale on the free tier) |

**Takeaway.** The "confidently blind" RAG failure (confident fabrication on
unanswerable queries) is real but **not the default** across models — command-a is the
clear outlier here; gemini/qwen/gpt-oss hedge. This strengthens the thesis's
*system-specific* framing (the failure's presence is gated by the system, not
guaranteed by the task). Free-tier daily caps (Cohere 1000/mo trial; Google RPD;
Groq daily tokens; GitHub tiny RPD) are what bound the fabricator leg's n, not
methodology; the committed harness reruns at n≥200 with paid/fresh keys.
