# When an AI's own notes blind it

An AI agent sees a place badly, writes a wrong note, and comes back for a better look. If it reads its note first,
does it correct the mistake? **After a poor first look, often not. After a good one, the note does little harm.**

![Accuracy gained by not reading the note, for three models](paper/figure1.png)

- **Small models** repeat their note. Looking without it and combining the answers outside the model gained 13 to 26 points after a poor first look.
- **A larger model** (Gemma 4 26B) did better when its note also said how clear the view was: 54% to 63%. This passed its rule only narrowly and needs a repeat.
- Our method is **not confirmed** by our own rules: one no-harm check landed on its limit.

Start here: [one-page summary](paper/ONE_PAGE.md) · [draft paper (PDF)](paper/arxiv/main.pdf) · [related work](docs/RELATED_WORK.md) · [roadmap](docs/ROADMAP.md) · [rules and results per test](second_look)

> **Status: research in progress (December 2026), not peer reviewed.** Pass and fail rules are pushed before each run, and failed ideas are kept.

---

# Earlier study: can an AI tell when it can no longer see?

An AI model can lose the evidence it needs and still answer with full confidence. A satellite
classifier shown heavy noise calls almost everything the same class, and says it is sure. This
project measures that failure and builds a check for it.

**The question:** *can a system notice that its evidence is no longer good enough, for kinds of
damage it has never seen, when it was set up using only good examples?*

> **Outcome:** our first check failed its confirmation test. The rules were
> [written down in advance](docs/RESEARCH_PLAN.md), so we report it as a failure and say what it taught us.

## What we found

A *silent error* is an input the system accepts and gets wrong. Every method here accepts about 80% of clean
images, so none can win by refusing everything.

We built a "weakest-link check": trust an answer only as much as the *worst* of several measures of how well
the image fits it. It is set up on clean images only.

| | plain model | weakest-link check |
|---|---|---|
| **Development:** EuroSAT, small network, unseen noise | 69% | 7% |
| **Confirmation:** RESISC45, pretrained ResNet-50, unseen noise | **1.2%** | **2.7%, worse** |
| Same confirmation run, heavy pixelation | 16.5% | 0.1% |

**Why it failed: damaged is not the same as at risk.** Noise ruins the small network but hardly touches the
pretrained one, which still gets about 90% of noisy images right. A check that looks for damage refuses those
right answers. It helps when damage breaks the model (pixelation, 20% accuracy) and hurts when it does not.

So the check must ask not "is this input damaged?" but **"does the damage matter for this decision?"** The project has since moved to the question above.

![Development result by method and by kind of damage](docs/assets/damage_aware_eurosat_scratch.png)

*Development data only. This result did not carry over to the second dataset.*

## Does it work beyond images?

Partly. In a small question-answering pilot, checks that read the passage caught broken evidence far
better than the model's own confidence: with the wrong passage, silent errors fell from 32% to 1%. But a
simple count of question words found in the passage did as well as the weakest-link rule, and **nothing
helped when the passage was on topic but did not contain the answer** (71% → 70%). Catching evidence that
looks fine but is not enough is the open problem. Details are in the
[research plan](docs/RESEARCH_PLAN.md), Amendment 2.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision scikit-learn pandas pyarrow pillow matplotlib
python notebooks/colab_damage_aware.py --dataset eurosat --backbone scratch --seeds 0 1 2 --hold noise
```

The data downloads itself. To repeat the confirmation run on a free Colab GPU, follow
[`notebooks/COLAB_RUNBOOK.md`](notebooks/COLAB_RUNBOOK.md).

## What is in this repository

| Part | What it shows | Read |
|---|---|---|
| Research plan | The question, fixed pass/fail rules, what failed | [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) |
| Vision | Models stay confident while failing, on two satellite datasets and a pretrained ResNet-50 | [`docs/REPORT.md`](docs/REPORT.md) §3 |
| Question answering over documents | One model invented answers to every unanswerable question; checking answers against the passage cut that to 31.5% | [`docs/REPORT.md`](docs/REPORT.md) §4 |
| Reinforcement learning | Agents with degraded observations, against a mathematically optimal baseline | [`docs/REPORT.md`](docs/REPORT.md) §2, [environment guide](docs/RL_ENVIRONMENT.md) |
| Theory | Why one global temperature cannot fix this | [`docs/THEORY.md`](docs/THEORY.md) |
| Every number and its command | | [`docs/RESULTS_MANIFEST.md`](docs/RESULTS_MANIFEST.md) |

## Limits

- Two satellite datasets, one network each, with computer-made damage.
- Some rivals are our own re-implementations, marked * in the figure.
- An earlier version claimed that information theory rules out such a check. That was wrong and is
  [corrected in the report](docs/REPORT.md).

## License

MIT, see [`LICENSE`](LICENSE).
