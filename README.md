<div align="center">

# 🗂️ LLM Comics Benchmark

**Can a vision LLM put shuffled comic panels back in order?**

1794 xkcd comics · 7305 panels · Claude and GPT generations from small models to flagships · cost vs quality

[![python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![status](https://img.shields.io/badge/status-v2%20%E2%80%94%20runs%20pending-f2a600)](#status)
[![models](https://img.shields.io/badge/models-15-257de0)](#models)
[![runs via](https://img.shields.io/badge/runs%20via-OpenRouter-6566F1)](https://openrouter.ai/docs/batch-quickstart)
[![code license](https://img.shields.io/badge/code-CC%20BY%204.0-00b894)](LICENSE)
[![data](https://img.shields.io/badge/comics-xkcd%20CC%20BY--NC%202.5-9c9c9c)](https://xkcd.com/license.html)

[How it works](#how-it-works) · [Models](#models) · [Plan and budget](#plan-and-budget) ·
[Related work](#related-work) · [Quickstart](#quickstart) · [Citation](#citation)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/task-dark.png">
  <img alt="Four shuffled panels of xkcd 571 labelled Panel 1 to 4, the expected answer 2, 4, 1, 3, and the original strip" src="docs/img/task-light.png">
</picture>

Ordering panels needs more than reading the pictures: the model has to see what changes between
panels, find the setup and the punchline, and turn that into a story. In the comic above, the
counter overflowing from 32,767 to −32,768 *is* the joke, and it also fixes the order. Panel
ordering is cheap to score automatically, hard to game, and graded rather than pass/fail, which
makes it a good probe of narrative understanding across model sizes and reasoning budgets.

## Status

**v2 is built, no model has been run yet.** The 2024 numbers turned out to be void (see
[below](#v2-why-the-2024-numbers-are-void)). The pipeline, the difficulty-weighted subset and the
chart are ready; results and the cost-vs-quality chart will appear here after the run.

## How it works

```mermaid
flowchart LR
    A["1794 xkcd comics<br/>cut into panels"] --> B["fixed random shuffle<br/>per comic"]
    B --> C["screening on all comics<br/>Haiku 5.5 · GPT-6 Luna · GPT-6.2 Sol"]
    C --> D["difficulty strata<br/>panel count × tercile"]
    D --> E["core subset · 130 comics<br/>every model, default effort"]
    D --> F["frontier subset · 50 comics<br/>reasoning-effort sweep"]
    C --> G["weighted scores =<br/>full-dataset estimates"]
    E --> G
    F --> G
    G --> H["cost vs quality chart<br/>one line per generation"]
```

1. **Task.** The panels of one comic are shown in a random order, each after a `Panel k:` label. The
   model describes the panels, explains the plot and ends with
   `The correct order of the panels is: 2, 4, 1, 3`. Each comic has its own uniformly random
   shuffle, the same for every model.
2. **Metric.** The loss of one comic averages two normalised distances between the predicted and
   the true order: the share of panels outside the longest correctly ordered run
   `(n − LCS)/(n − 1)` and the adjacent swaps needed to fix it, divided by `n(n − 1)/2`.
   0 is perfect, 1 is reversed, a random order scores **0.526** on this dataset. Charts show
   `quality = 1 − loss`.
3. **Difficulty-weighted subset.** Running every model on every comic is wasteful. Cheap and strong
   screening models run on all comics; their mean loss is a comic's difficulty. Comics are grouped
   by panel count × difficulty tercile, and hard groups are sampled up to ~3× denser than easy ones,
   since what every small model solves says little about flagships. Each sampled comic carries the
   weight `N_h / n_h`, so the weighted mean is an unbiased estimate of the full-dataset score with a
   standard error, whatever the screeners were.
4. **Cost.** Every answer records its tokens, reasoning tokens and price. The x axis of the chart is
   the list price of 1000 comics, so models are compared at list price even though the run itself
   uses the discounted flex and batch tariffs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dataset-dark.png">
  <img alt="Bar chart: 551 comics with 2 panels, 263 with 3, 514 with 4, 299 with 5-6, 104 with 7-9, 63 with 10 or more" src="docs/img/dataset-light.png">
</picture>

Panels were cut with [Kumiko](https://github.com/njean42/kumiko). Comics where the strong screeners
agree on the same "wrong" order are listed for a manual check: usually a bad cut or reading order.

## Models

A line on the chart is one generation, from the smallest model to the flagship, at the default
reasoning effort (`medium`; `high` for models without medium; as-is for models without a
reasoning control).

| Line | Models | Reasoning sweep |
|---|---|---|
| **Claude 5.5** | Haiku 5.5 · Sonnet 5.5 · Opus 5.5 · Fable 5.2 | Opus 5.5: low, high |
| **Claude 4.x** | Haiku 4.5 · Sonnet 4.6 · Opus 4.8 | |
| **GPT-6.2** | Sol · Astra | Sol: low, high, xhigh |
| **GPT-6** | Luna · Sol · Astra | |
| single points | Grok 4.7 · DeepSeek V4.1 Flash · GPT-4o (the 2024 baseline) | |

GPT-6 and GPT-6.2 have no Terra size, and GPT-6.2 has no Luna yet (OpenRouter, 2026-12-04).
The registry with prices, tariffs and efforts is [`bench/registry.py`](bench/registry.py).

## Plan and budget

The run is sized for about **$50**:

| Stage | What | Comics | Est. cost |
|---|---|---|---|
| 0 · smoke | all 15 models, synchronous, to check that answers parse and efforts apply | 5 | $3 |
| 1 · screening | Haiku 5.5 and GPT-6 Luna (medium), GPT-6.2 Sol (low) | 1794 | $12 |
| 2 · core | every model at its default effort | 130 | $32 |
| 3 · sweep | Opus 5.5 low/high, GPT-6.2 Sol high/xhigh | 50 | $5 |
| | **total** | | **$52** |
| options | Fable 5.2 and Astra sweeps, Opus 5.5 xhigh/max, Claude 5 and GPT-5.6 lines, Qwen4 Max, GLM-5.4 | | +$51 |

The cheapest tariff of each model is used: OpenRouter's [Batch API](https://openrouter.ai/docs/guides/features/batch-api)
(Claude, GPT-6.2, GPT-4o, Grok; about −50%) or the [flex service tier](https://openrouter.ai/docs/guides/features/service-tiers)
(GPT-6, DeepSeek; about −50%). Estimates assume 1.5k reasoning tokens per 4-panel comic at medium
effort; [`budget.py`](budget.py) switches to measured token counts after the smoke test, and the
subset size is picked after screening to keep the total. With 130 comics a model's score has a
standard error of about ±0.03; differences between models on the same comics are tighter.

## v2: why the 2024 numbers are void

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/legacy-bug-dark.png">
  <img alt="Loss by panel count for the 2024 runs: on 2-panel comics GPT-4o-mini scores 0.87 and GPT-4o 0.73, worse than the random order at 0.5" src="docs/img/legacy-bug-light.png">
</picture>

The first version reseeded the random generator with 42 before every comic, so all comics with
the same panel count got the same permutation: every 2-panel comic was shown reversed. Models that
like to answer "in the order shown" lost all of them, which is how GPT-4o-mini ended up worse than
random (0.57 overall). The 2024 code and results stay in [`legacy/`](legacy) for the record. v2 also:

- labels every image `Panel k:` and parses the answer strictly as a permutation, with retries and a
  doubled token cap for truncated answers; a comic that fails 3 times counts as a random guess;
- runs any model through OpenRouter in `sync`, `flex` or `batch` mode from one request body, and
  resumes interrupted runs;
- serves panels from the [`panels`](https://github.com/KindYAK/vllm-comics-benchmark/tree/panels)
  branch under content-hash names, because the Batch API takes images only by URL and a name must
  not reveal the panel position.

## Related work

Shuffled-sequence ordering is an old idea; applied to comics and multimodal LLMs it took off in
2025. This repository went public on **2024-10-23** with GPT-4o and GPT-4o-mini runs.

| Date | Work | Relation |
|---|---|---|
| 2016 | [Sort Story](https://arxiv.org/abs/1606.07493) (Agrawal et al., EMNLP) | order jumbled photo-story images and captions; pre-LLM |
| 2017 | [COMICS](https://arxiv.org/abs/1611.05118) (Iyyer et al., CVPR) | predict the next panel's text or image, not reordering |
| Jan 2024 | [Mementos](https://arxiv.org/abs/2401.10529) | LLM reasoning over image sequences, including 155 wordless comics; descriptions, not ordering |
| Jun 2024 | [MuirBench](https://arxiv.org/abs/2406.09411) | multi-image benchmark with an image ordering task |
| **Oct 2024** | **this repository** | shuffled xkcd panels → order, GPT-4o and 4o-mini |
| Oct 2024 | [Exceptional Cases](https://arxiv.org/abs/2410.18001) (Kang et al.) | includes ordering shuffled graphic-novel images; posted the same day |
| Nov 2024 | [Drawing Insights](https://bmva-archive.org.uk/bmvc/2024/papers/Paper_650/paper.pdf) (BMVC) | self-supervised panel representations, panel order classification |
| Feb 2025 | [StripCipher](https://arxiv.org/abs/2502.13925) | reorder shuffled panels of silent comics |
| Mar 2025 | [ComicsPAP](https://arxiv.org/abs/2503.08561) | pick the missing panel of a strip |
| Sep 2025 | [PixelHumor](https://arxiv.org/abs/2509.12248) (EMNLP Findings) | 2,800 comics from 7 sources including xkcd, with panel sequencing |
| Nov 2025 | [AI4VA-FG](https://arxiv.org/abs/2511.06490) | panel and dialog reordering |
| 2026 | [CHROMIC](https://aclanthology.org/2026.eacl-long.205.pdf) (EACL) · [ComicVQA](https://aclanthology.org/2026.findings-acl.1268/) (ACL Findings) · [CMPM](https://arxiv.org/abs/2608.26866) | panel reordering, panel sorting, multi-panel memes |

What this repository adds: the current model generations side by side, priced, as a cost-vs-quality
frontier with reasoning-effort sweeps, on a difficulty-weighted subset that keeps full-dataset
estimates.

## Quickstart

```bash
git clone https://github.com/KindYAK/vllm-comics-benchmark.git && cd vllm-comics-benchmark
poetry install
echo "OPENROUTER_API_KEY=sk-or-..." >> .env

python run.py --model role:core --limit 5 --mode nobatch --dry-run   # what it would cost
python run.py --model role:core --limit 5 --mode nobatch             # 0 · smoke test
python budget.py                                                     #     re-estimate with real tokens
python run.py --model role:screen                                    # 1 · screening, all comics
python make_subset.py                                                #     -> subsets/core.json, frontier.json
python run.py --model role:core --subset subsets/core.json --no-wait                       # 2
python run.py --model role:frontier --effort sweep --subset subsets/frontier.json --no-wait  # 3
python run.py --collect                                              # wait for batches
python aggregate.py && python plot.py                                # summary.csv, chart
```

`--dry-run` prints the plan and its cost estimate without sending anything; `--max-cost 10` refuses a
call whose estimate is higher and stops a synchronous run once it has spent that much. After the
smoke test, check in `results/raw/` that answers parse and that `reasoning_tokens` change with the
effort. The panel images (`data/xkcd/<comic>/panel_k.jpg`) are not in the main branch; the
[`panels`](https://github.com/KindYAK/vllm-comics-benchmark/tree/panels) branch has them under hashed
names, mapped in [`data/panel_urls.json`](data/panel_urls.json).

<details>
<summary><b>Repository layout</b></summary>

| Path | |
|---|---|
| [`bench/data.py`](bench/data.py) | comics, panels, the per-comic shuffle |
| [`bench/prompt.py`](bench/prompt.py) | prompt and answer parsing |
| [`bench/client.py`](bench/client.py) | OpenRouter request body, sync and flex calls, result records |
| [`bench/batch.py`](bench/batch.py) | Batch API: submit, poll, results |
| [`bench/registry.py`](bench/registry.py) | models, lines, tiers, tariffs, prices, efforts, roles |
| [`bench/metrics.py`](bench/metrics.py) | loss and the stratified estimator |
| [`bench/estimate.py`](bench/estimate.py) | token and cost estimates, calibrated from results |
| [`run.py`](run.py) | run models: resume, budget guard, batches |
| [`make_subset.py`](make_subset.py) | difficulty-stratified subsets and suspicious comics |
| [`aggregate.py`](aggregate.py) · [`plot.py`](plot.py) | summary table and the cost-vs-quality chart |
| [`budget.py`](budget.py) | cost of the plan, stage by stage |
| [`publish_panels.py`](publish_panels.py) | stage panels under hashed names for the `panels` branch |
| [`docs/make_figures.py`](docs/make_figures.py) | the figures of this page |
| [`legacy/`](legacy) | the 2024 code and results |

</details>

## Citation

```bibtex
@misc{yakunin2024comicsbench,
  title        = {LLM Comics Benchmark: restoring the order of shuffled xkcd panels},
  author       = {Yakunin, Kirill},
  year         = {2024},
  howpublished = {\url{https://github.com/KindYAK/vllm-comics-benchmark}},
  note         = {v2, 2026}
}
```

## License

Code: [CC BY 4.0](LICENSE). Comics: [xkcd](https://xkcd.com/) by Randall Munroe,
[CC BY-NC 2.5](https://xkcd.com/license.html); this project is non-commercial and links every
comic to its source number. Thanks to [Kumiko](https://github.com/njean42/kumiko) for the panel cutter.
