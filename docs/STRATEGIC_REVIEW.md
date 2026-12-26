# Strategic review — where this project stands, against the literature

> **Correction (Dec 2026).** Wherever this review says the ensemble's disagreement (MI) "collapses", or that a detector is
> itself bound by the information loss, that is wrong: MI rose with damage in our data. See `REPORT.md` §6.

A deliberately impartial review of the "confident blindness under information loss"
project: what has value, whether the direction and the goal are right, and a finalized
plan. Grounded in a literature scan (Dec 2026). **Caveat:** the papers below were read
as search snippets/abstracts, not in full — verify specifics before citing numbers.

---

## 0. Executive answer (the blunt version)

- **Is the goal good?** Yes. Reliability-under-information-loss is an active, high-stakes
  area — the field is publishing on *exactly* our question right now (e.g. a 2026
  clinical-VQA paper reports "accuracy collapses when the correct answer is removed, but
  uncertainty does not rise to match" — our confident-blindness, as an analogy: that paper hides the correct multiple-choice option, not input evidence). A good
  target *because* others care; but that also means it is **crowded**, so novelty cannot
  come from the phenomenon itself.
- **Is the path right?** Mostly. Diagnosis → impossibility proof → fix is the correct
  arc. The two corrections needed: (1) **position explicitly against existing work** or
  risk the "this is already known" rejection; (2) land an **affirmative** fix (external
  grounding), because our internal-disagreement fixes honestly *fail*.
- **What has real value?** Not the individual phenomena (all known). The value is the
  **cross-modal unification under one honest lens**, the **impossibility proof + exact
  toy**, and — most distinctively — the **cross-modal unification of the *fix's* limit**
  (ensemble-disagreement collapse in vision ↔ self-consistency collapse in RAG). Plus a
  reproducibility/honesty discipline most papers lack.
- **Realistic ceiling.** A strong **portfolio piece** now; a plausible **workshop paper**
  (reliable/robust-ML or "I Can't Believe It's Not Better") with the affirmative fix
  landed; a **main-conference** submission only with either a novel working method or a
  sharper theorem. For an undergrad building a research profile, this is already well
  above bar and on the right trajectory.

---

## 1. Three-role review

### Role A — the skeptical peer reviewer (what gets this rejected)
- **"Each pillar re-derives a known result."** Temperature scaling failing under shift is
  Ovadia 2019 and successors; ensembles failing under severe shift via correlated errors
  is NeurIPS 2022; LLM over-/under-abstention is a 2024–2026 cottage industry;
  confidence–competence decoupling is being published *now* for VLMs and clinical VQA.
  **Mitigation:** stop selling the phenomenon; sell the *unification + proof + fix-limit*.
- **"'Law' and 'cross-modal' are overclaims."** It is a shared *failure mode* aligned by a
  shape-only normalization. **Mitigation:** already softened in the docs; keep calling it
  a recurring failure mode, reserve "law" for the proven part.
- **"The RL leg is weak and partly contradicts the literature."** POPGym (2023) found RNNs
  *surpass* transformers in RL POMDPs — the opposite ordering to our retention claim; and
  our confidence leg has the win÷ceiling>1 caveat. **Mitigation:** either tighten (second
  architecture, fix the ceiling) or demote RL to a qualitative parallel.
- **"The fix doesn't work."** Internal-disagreement fixes fail in the severe regime.
  **Mitigation:** reframe that as the *finding* (the detector signal is itself subject to
  information loss) **and** add the affirmative external-grounding fix.

### Role B — the literature-grounded strategist (where we sit)
- **Corroborated (good — we're not wrong):** ensembles' benefit is bounded by error
  diversity and collapses under correlated errors (NeurIPS 2022, da18c47…); "none of the
  methods report a reasonable increase in uncertainty under distribution shift"; temp
  scaling degrades and can go *worse* than uncalibrated under severe shift (2506.09593,
  2507.07780). Our empirics line up with the field — reassuring, not novel.
- **Pre-empted (watch out):** a 2023 paper already proves *limitations of temperature
  scaling* under distribution overlaps (arXiv 2306.00740). Our heteroscedastic-variance
  bound is a *different, cleaner* instance, but we must cite theirs and state the delta.
- **Converging concurrently (cite as corroboration, differentiate on breadth):** VL-
  Calibration (decoupled visual vs reasoning confidence), "instinct vs reflection"
  unified reliability, UMUI/CLUE (unified multimodal uncertainty across text/audio/video),
  and the clinical-VQA decoupling result. These are mostly VLM-centric; **our RL+vision+RAG
  breadth and the fix-limit framing are the open lane.**
- **Our genuine lane (defensible novelty):** (1) one honest lens across three *disparate*
  modalities incl. RL; (2) the proof + exact toy as a teaching spine; (3) the **fix-limit
  unification** — showing the *same* disagreement-signal collapse in vision (MI) and RAG
  (self-consistency), which the separate literatures have not connected.

### Role C — the pragmatic PI / mentor (what to actually do)
- **Pick the headline and defend it.** *"Information-loss miscalibration is a recurring,
  cross-modal failure mode; a single global temperature provably cannot fix it; and
  internal-disagreement fixes fail the same way across modalities, while external
  grounding can succeed — so reliability must be matched to the failure mode and verified
  under shift."* Everything else is supporting evidence.
- **Land one affirmative fix** so the story isn't all-negative: the RAG **verifier /
  external-grounding** experiment (below). The literature says this is the right lever —
  and tells us its *known* failure mode to test honestly.
- **Decide the purpose now.** If it's a portfolio/learning artifact: it's essentially done
  and excellent; polish and ship the site. If it's a workshop paper: add the affirmative
  fix + the literature positioning, then write it up. Don't drift between the two.
- **Protect the weakest leg (RL).** Either one more architecture + the ceiling fix, or an
  explicit "qualitative parallel" label. Don't let it be the thing a reviewer swings at.

---

## 2. Literature map (by theme → implication for us)

**Calibration / temperature scaling under shift**
- Ovadia et al. 2019, "Can you trust your model's uncertainty?" (research.google blog;
  arXiv 1906.02530) — canonical: accuracy *and* calibration degrade under shift; in-dist
  calibration gains don't transfer. → our temperature result is a known effect; cite as
  the baseline we instantiate + prove.
- "On the Limitations of Temperature Scaling for Distributions with Overlaps" (2306.00740)
  — *theoretical* TS-failure conditions. → nearest prior theory; cite and state our delta
  (per-input optimal-temperature variance lower bound).
- "Where are we with calibration under dataset shift…" (2507.07780); "Beyond
  Overconfidence: Foundation Models…" (2506.09593) — post-hoc helps less as shift grows,
  can be *worse* than uncalibrated; newer backbones decay less / can be *under*confident.
  → directly explains our CIFAR-10 "under-confident, not confidently-wrong" refinement.

**Ensembles / uncertainty under shift**
- NeurIPS 2022 (da18c47…) — ensemble *diversity* doesn't drive OOD benefit; a larger single
  model can match; gains need *diverse errors*. → exactly our ensemble finding (correlated
  errors ⇒ MI collapse ⇒ partial fix). Cite as the mechanism behind our result.
- Lakshminarayanan et al. 2017 (deep ensembles, canonical baseline). → the method we test.

**LLM abstention / RAG faithfulness**
- "Don't Hallucinate, Abstain" (ACL 2024, 2402.00367) — self-consistency is a baseline;
  unstable, data-dependent; self-evaluation is unreliable (hallucination/confirmation
  bias). → corroborates our self-consistency failure; motivates *external* signals.
- **GRAB-RAG (2608.22228)** — prompt-based abstention fails under *misleading* context; an
  **NLI verifier recovers coverage but fails when parametric memory and the misleading
  passage agree on the same wrong answer.** → **the single most useful pointer**: tells us
  the verifier experiment's exact expected success *and* its honest failure mode to test.
- HALT-RAG (2509.07475) — post-hoc NLI-ensemble hallucination detector with reject option.
- "…Trustworthiness of LLMs in RAG… Learning to Refuse" (2409.11242) — SOTA models lean on
  *parametric* knowledge even in RAG. → why our distractor gets fabricated so consistently.
- Conformal Abstention (2405.01563) — self-consistency + conformal guarantees on
  hallucination rate. → a *principled* fix direction with coverage guarantees.
- "Know Your Limits" survey (2407.18418); AbstentionBench 2025 (reasoning FT hurts
  abstention). → framing + a caution for any "just fine-tune to abstain" instinct.

**RL memory / POMDPs**
- POPGym (2303.01859) — RNNs *surpass* transformers/linear-transformers in RL. →
  tensions with our retention crossover; engage honestly.
- "Rethinking Transformers in Solving POMDPs" (2405.17358) — transformers provably
  struggle on some (regular-language) POMDPs. → nuance for our transformer-wins claim.
- Fast-and-Forgetful Memory (2310.04128); POPGym Arcade (2503.01450, "recurrent policies
  corrupted by old OOD observations"). → richer memory baselines + an OOD-obs angle that
  rhymes with our information-loss framing.

**Cross-modal decoupling (concurrent)**
- Clinical-VQA "Uncertainty Is Not a Safety Net…" (2606.16583) — "accuracy collapses when
  the correct answer is removed, but uncertainty does not rise." → our confident blindness,
  concurrently, in a 4th modality. Cite as independent corroboration; differentiate on
  breadth + proof + fix-limit.
- VL-Calibration (2604.09529); "instinct vs reflection" unified reliability; UMUI/CLUE
  (unified multimodal uncertainty). → the decoupling idea is in the air; our RL+RAG breadth
  and the fix-limit unification are the gap.

**Information theory / selective prediction**
- Fano guide (1901.00555); conformal+information-theory bounding H(Y|X) incl. a model-
  agnostic Fano variant (2405.02140). → our DPI/Fano use is standard tooling; position as
  application, not new theory.
- Selective-classification evaluation flaws + **AUGRC** (2407.01032); shift-aware selective
  classification (2405.05160); selective-prediction gap decomposition under shift
  (2510.20242); "pair selective prediction with shift-detection safeguards" (2508.07556).
  → adopt AUGRC alongside AURC; frame our detector as the recommended shift-safeguard.

---

## 3. Finalized plan (what to do, in order)

**P0 — Decide purpose (you, one line).** Portfolio artifact, or workshop paper? This sets
how much of P2–P3 to do. Default recommendation: aim for workshop-paper quality; it costs
little extra and the portfolio value rises with it.

**P1 — Land the affirmative fix: RAG external-grounding verifier (1 Colab notebook).**
Add a verifier that checks whether the answer is entailed by the passage (an NLI model, or
the LLM-as-judge), and abstains if not. Test the *literature-flagged* failure mode
explicitly: does it catch the confident fabrication that self-consistency missed, and does
it *itself* fail when the distractor is parametrically plausible (GRAB-RAG)? Outcome either
way is publishable: "external grounding is the fix that works — except when parametric
memory and the distractor collude." This closes the arc with a positive result.

**P2 — Position against the literature (writing, no compute).** Add a Related Work section
(this file is the seed) to REPORT.md: state plainly what is known (Ovadia; NeurIPS-2022
ensembles; 2306.00740 TS theory; ACL-2024 abstention; POPGym) and our three differentiators
(breadth, proof+toy, fix-limit unification). Cite the concurrent decoupling papers as
corroboration. This is what converts "known results" into "known results, unified and
pushed further."

**P3 — Shore up metrics + the weak leg (small).** (a) Add **AUGRC** alongside AURC in the
vision/ensemble analysis (2407.01032). *Status: implemented* — `risk_coverage()` in
`scripts/reliability_common.py` and the ensemble notebook now return AUGRC (generalized
risk-coverage, always ≤ AURC); the reported numbers populate on the next GPU ensemble run.
(b) RL: either a second architecture on the retention axis or an explicit "qualitative
parallel" caveat that engages POPGym's RNN-wins result. *Status: done* — the caveat is now
stated at the point of claim in §2 and in Related Work §8 (RL demoted to a qualitative
parallel); a second architecture remains the optional stronger move.

**P4 — Ship.** Make the site live; write the consolidated narrative; (optional) a short
arXiv/workshop write-up.

**Deliberately NOT doing (diminishing returns):** more vision datasets for the *diagnosis*
(breadth is already sufficient and corroborated); a bigger ensemble (theory + NeurIPS-2022
say it won't rescue the severe regime); chasing more API models for RAG (system-specificity
is already shown).

---

## 4. Verdict on the goal itself

The goal — *show information-loss miscalibration is cross-modal, provably not fixable by
the cheap knob, and fixable by the right (external) lever* — is **a good goal**: it is
real, timely, safety-relevant, and the field validates its importance. Its **risk is
crowding**, neutralized by the three differentiators above. The **path is right** provided
we (1) position against the literature instead of around it, and (2) end on an affirmative
fix rather than only a proof-of-impossibility. With those two moves, this is a coherent,
honest, and genuinely useful contribution — and an excellent research-training artifact.
