# LLM Comics Benchmark

Can a vision LLM put the shuffled panels of a comic back in order? The panels of
1794 [xkcd](https://xkcd.com/) comics (7305 panels, cut with
[Kumiko](https://github.com/njean42/kumiko)) are shown in a random order, labelled
Panel 1…N, and the model has to name the story order.

## Metric

`loss` for one comic is the average of two normalised distances between the
predicted and the true order (`bench/metrics.py`):

- **LCS loss**: the share of panels outside the longest correctly ordered run, `(n − LCS) / (n − 1)`;
- **bubble-sort distance**: adjacent swaps needed to fix the order, divided by the maximum `n(n−1)/2`.

0 is a perfect order and 1 a reversed one. A uniformly random order scores **0.526** on this
dataset (0.50 on 2- and 3-panel comics, 0.63 on comics with 10+ panels). Charts show
`quality = 1 − loss`.

## v2: what changed (December 2026)

The 2024 numbers are **not valid** and are kept only in `legacy/`:

| Model (2024 run) | loss | loss on 2-panel comics |
|---|---|---|
| random | 0.526 | 0.50 |
| GPT-4o-mini | 0.57 | 0.87 |
| GPT-4o | 0.42 | 0.73 |

- **Fixed shuffle.** `random.seed(42)` ran before every comic, so all comics with the same
  number of panels got the same permutation: every 2-panel comic was shown reversed, every
  4-panel one as [4, 2, 1, 3]. Models that like to answer "as shown" lost every 2-panel comic,
  which is why GPT-4o-mini was worse than random. Now each comic has its own uniformly random
  permutation (`bench/data.py: shown_order`), the same for every model.
- **Labelled panels.** Each image follows a `Panel k:` text label, so the numbers in the answer
  are unambiguous.
- **Parsing.** The order is taken from the last "order of the panels is …" line and must be a
  permutation of 1…N; otherwise the comic is retried (truncated answers get a doubled token
  cap). After 3 failures the comic is scored as "kept as shown", which with a random shuffle is
  exactly a random guess.
- **Crashes.** The old code passed `timeout=` to a function without that parameter and sent
  `temperature=0`, which current reasoning models reject.
- **OpenRouter, three tariffs.** One request body for `sync`, `flex` (service tier, about −50%,
  slower) and `batch` (Batch API, about −50%, results within 24 h). Every answer records its tokens,
  reasoning tokens and cost, and runs resume after interruption.
- **Batch needs public image URLs.** Panels are published on the orphan branch
  [`panels`](https://github.com/KindYAK/vllm-comics-benchmark/tree/panels) under
  content-hash names, so a URL says nothing about the panel position
  (`publish_panels.py`, `data/panel_urls.json`).

## Plan: difficulty-stratified subset

17 models (bench/registry.py). A line on the chart is one generation:

| Line | Models |
|---|---|
| Claude 4.x | Haiku 4.5, Sonnet 4.6, Opus 4.8 |
| Claude 5.5 | Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2 |
| GPT-6 | Luna, Sol |
| GPT-6.1 | Terra, Sol |
| GPT-6.2 | Sol, Astra |
| single points | Grok 4.7, Qwen4 Max, DeepSeek V4.1 Flash; GPT-4o as the 2024 baseline |

| Stage | What | Comics | Est. cost |
|---|---|---|---|
| 0 smoke | every model at its default effort, synchronous | 8 | $4 |
| 1 screening | Haiku 5.5 and GPT-6 Luna at medium, Sonnet 5.5 and GPT-6.2 Sol at low | all 1794 | $20 |
| 2 core | one point per model at the default effort | 200 | $47 |
| 3 effort sweep | Opus 5.5 (low/high/xhigh), Fable 5.2 (low/high), GPT-6.2 Sol (high/xhigh), GPT-6.2 Astra (low/high) | 100 | $41 |
| | **total** (25% reserve: $140) | | **$112** |
| options | Claude 5 line (Sonnet 5, Opus 5), GPT-5.6 line (Luna, Terra), GLM-5.4, 4o-mini; Opus 5.5 max, Fable 5.2 / Astra xhigh | | +$59 |

Estimates assume 1.5k reasoning tokens per 4-panel comic at medium effort (0.6k low, 3.5k
high, 7k xhigh, 12k max), list prices of 2026-12-04 and the cheapest tariff each model has
(`bench/registry.py`). `budget.py` replaces the assumptions with measured token counts once
results exist; re-run it after the smoke test.

**Default effort.** One point per model is taken at `medium`; models that only offer
low/high (Qwen4 Max, DeepSeek) use `high`; models without a reasoning control (GPT-4o,
Haiku 4.5) run as they are.

**Screening.** Difficulty is measured by small *and* strong models of two vendors: small ones
(Haiku 5.5, GPT-6 Luna) separate the easy comics from the rest; strong ones at low effort
(Sonnet 5.5, GPT-6.2 Sol) find the comics that stay hard near the top, which is where the
expensive models need to be told apart, and when both agree on the same "wrong" order the
panel cut is probably broken. The choice of screeners cannot bias any score, because the
weights below undo the selection; it only decides where the subset buys precision. The
screening runs are not wasted: they are the screeners' own points (or effort branches),
measured on every comic.

**Sampling by difficulty** (`make_subset.py`):

1. Difficulty of a comic = mean loss of the screeners.
2. Strata = panel-count bucket (2 | 3 | 4 | 5–6 | 7–9 | 10+) × difficulty tercile within the bucket.
3. Stratum *h* gets `n_h ∝ N_h · (0.3 + mean difficulty_h) · bucket factor` comics, at least 4.
   Hard comics are sampled up to ~3× denser than easy ones. The bucket factor (0.5 for 2
   panels … 2.0 for 10+) down-weights 2-panel comics, where a coin flip is right half the time
   and many are cut artifacts, and up-weights long ones, where the loss is graded.
4. Each comic is weighted `N_h / n_h`, so the weighted mean over the subset estimates the
   mean over all 1794 comics (stratified estimator with its standard error). Screeners run on
   everything, which also checks that the subset estimate matches the full-set number.
5. Comics where the two strong screeners agree on the same wrong order go to
   `subsets/suspicious.json`: usually a bad panel cut or reading order, worth checking by eye.

The frontier subset (100) is a stratified sub-sample of the core subset, so sweep points
use the same comics as the default-effort points.

## Running

```bash
poetry install
echo "OPENROUTER_API_KEY=sk-or-..." >> .env

python run.py --model role:core --limit 8 --mode nobatch   # 0: smoke test
python budget.py --subsets subsets                     #    re-estimate with measured tokens
python run.py --model role:screen                      # 1: screening, all comics, --no-wait ok
python make_subset.py                                  #    -> subsets/core.json, frontier.json
python run.py --model role:core --subset subsets/core.json --no-wait     # 2
python run.py --model role:frontier --effort sweep --subset subsets/frontier.json --no-wait  # 3
python run.py --collect                                # wait for batches, write results
python aggregate.py                                    # results/summary.csv
python plot.py                                         # results/cost_vs_quality.png
```

After the smoke test, check in `results/raw/` that every model's answers parse and that
`reasoning_tokens` actually change with the effort (the sweep relies on OpenRouter passing
the effort through). `--dry-run` prints the plan and its estimated cost; `--max-cost 20` refuses a call whose
estimate is higher and stops a synchronous run once it has spent that much. OpenRouter
reserves `requests × max_tokens × price` per batch against the balance at submit, so large
batches may need a balance above the expected cost; `--batch-size` splits them.

## Chart

`plot.py` draws cost (list price of 1000 comics, log scale) against quality, in three panels
with shared axes (Claude, GPT, other vendors). A line is one generation (for example
Claude 5.5: Haiku → Sonnet → Opus → Fable) at the default effort; dotted branches are effort
sweeps. `python plot.py --demo` renders the layout with fake numbers.

## Files

| Path | |
|---|---|
| `bench/data.py` | comics, panels, the per-comic shuffle |
| `bench/prompt.py` | prompt and answer parsing |
| `bench/client.py` | OpenRouter request body, sync/flex calls, result records |
| `bench/batch.py` | Batch API: submit, poll, results |
| `bench/registry.py` | models, lines, tiers, tariffs, prices, efforts |
| `bench/metrics.py` | loss and the stratified estimator |
| `run.py`, `make_subset.py`, `aggregate.py`, `plot.py`, `budget.py`, `publish_panels.py` | the pipeline |
| `results/raw/*.jsonl` | one line per attempt: answer, loss, tokens, cost |
| `legacy/` | the 2024 code and results (invalid, see above) |

## Data and license

Comics are by Randall Munroe, [xkcd.com](https://xkcd.com/license.html), CC BY-NC 2.5. The
panel images live on the `panels` branch; the `data/xkcd/` folder (one folder per comic with
`panel_0.jpg`, `panel_1.jpg`, … in reading order) is not in the main branch.

Code: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
