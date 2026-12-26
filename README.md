# Can an AI tell when it can no longer see?

An AI model can lose the evidence it needs and still answer with full confidence. A satellite
classifier shown heavy noise calls almost everything the same class, and says it is sure. This
project measures that failure and builds a check for it.

**The question:** *can a system notice that its evidence is no longer good enough, for kinds of
damage it has never seen, when it was set up using only good examples?*

> **Status: research in progress (December 2026).** The main result below comes from the dataset used
> to develop the method. The rules for judging a second, held-back dataset were
> [written down in advance](docs/RESEARCH_PLAN.md); that run has not been done yet.

![Silent errors by method and by kind of damage](docs/assets/damage_aware_eurosat_scratch.png)

## Main result so far

A *silent error* is an input the system accepts and gets wrong. Every method below accepts about 80% of
clean images, so none can win by refusing everything.

On satellite images with noise that no method had seen, the plain model makes silent errors on **69%**
of images. Temperature scaling, an ensemble and training on other kinds of damage leave that at 67–70%.
The weakest-link check brings it down to **7%**.

It has a cost: on mild damage, silent errors go **up** (low contrast 19% → 28%, motion blur 12% → 16%).

## How the weakest-link check works

1. Measure how well the input fits the model's answer in several ways. For images: at several depths of
   the network, compare the image with clean examples of the class the model named.
2. Turn each measurement into a percentile among clean examples.
3. Trust the answer only as much as the **worst** of those percentiles.

It never needs an example of damage. The idea belongs to a known family: the closest published method
is [JTLA (ICML 2021)](https://arxiv.org/abs/2007.15147), and a comparison with its code is still to do.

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

The data downloads itself. For the second dataset on a free Colab GPU, follow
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

- One dataset and one small network so far for the main result, with computer-made damage.
- Some rivals are our own re-implementations, marked * in the figure.
- An earlier version claimed that information theory rules out such a check. That was wrong and is
  [corrected in the report](docs/REPORT.md).

## License

MIT, see [`LICENSE`](LICENSE).
