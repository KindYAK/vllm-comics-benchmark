<div align="center">

# 🗂️ LLM Comics Benchmark

**Can a vision LLM put shuffled comic panels back in order?**

1794 xkcd comics · 7305 panels · Claude 4.x, 5 and 5.5 · quality vs cost and reasoning effort

[![python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![comics](https://img.shields.io/badge/comics-1794-257de0)](#how-it-works)
[![runs via](https://img.shields.io/badge/runs%20via-Claude%20API%20%C2%B7%20OpenRouter-6566F1)](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
[![code license](https://img.shields.io/badge/code-CC%20BY%204.0-00b894)](LICENSE)
[![data](https://img.shields.io/badge/comics-xkcd%20CC%20BY--NC%202.5-9c9c9c)](https://xkcd.com/license.html)

[Results](#results) · [How it works](#how-it-works) · [v2](#v2-why-the-2024-numbers-are-void) · [Related work](#related-work) ·
[Quickstart](#quickstart) · [Citation](#citation)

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

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-lines-dark.png">
  <img alt="Quality against cost of 1000 comics, one line per Claude generation. Fable 5.2 at 0.86 is far above every other model; Opus 5, Opus 5.5, Opus 4.8 and Sonnet 4.6 cluster between 0.72 and 0.75; Haiku 5.5 reaches 0.65 for 50 cents, Haiku 4.5 0.58 for 2 dollars" src="docs/img/results-lines-light.png">
</picture>

Every model answered all 1794 comics at reasoning effort `medium` (Haiku 4.5 has no effort setting
and runs without thinking).

| Model | Generation | Quality ± SE | Exact order | $ per 1000 comics |
|---|---|---|---|---|
| Fable 5.2 | Claude 5.5 | **0.863** ± 0.006 | 75% | $21.7 |
| Opus 5 | Claude 5 | 0.748 ± 0.005 | 56% | $15.0 |
| Opus 5.5 | Claude 5.5 | 0.734 ± 0.005 | 59% | $12.3 |
| Opus 4.8 | Claude 4.x | 0.730 ± 0.005 | 51% | $19.3 |
| Sonnet 4.6 | Claude 4.x | 0.721 ± 0.005 | 47% | $12.0 |
| Sonnet 5.5 | Claude 5.5 | 0.702 ± 0.005 | 48% | $4.65 |
| Sonnet 5 | Claude 5 | 0.684 ± 0.005 | 44% | $5.04 |
| Haiku 5.5 | Claude 5.5 | 0.648 ± 0.006 | 38% | $0.51 |
| Haiku 4.5 | Claude 4.x | 0.577 ± 0.006 | 27% | $2.11 |
| random order | | 0.474 | | |

*Exact order* is the share of comics put back exactly right. Cost is the list price of the tokens
the answers used. The standard error treats the comics as a sample of comics like them; two models
compared on the same comics are measured more tightly, and [`results/paired.csv`](results/paired.csv)
gives those paired differences.

- **Fable 5.2 is in a league of its own.** It beats the next model, Opus 5, by 0.116 ± 0.007 on the
  same comics and puts three comics in four back in exactly the right order.
- **Below it, three generations of Opus and Sonnet bunch up between 0.68 and 0.75.** Opus 5.5 does
  not beat Opus 5 (−0.014 ± 0.006) and is level with Opus 4.8, though it is cheaper than both.
  Sonnet 4.6 still beats Sonnet 5.5 (+0.019 ± 0.007), at 2.6× the price.
- **The smallest model gained the most.** Haiku 5.5 beats Haiku 4.5 by 0.071 ± 0.008 at a quarter
  of the price; Sonnet 5.5 beats Sonnet 5 by 0.018 ± 0.007.
- At most 3 of 1794 answers per model failed (refusals, content filtering, answers that are not a
  permutation); they count as random guesses.

### Reasoning effort

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-sweep-dark.png">
  <img alt="Quality at efforts low, medium, high, xhigh and max for Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2. Fable gains 0.04 from medium to xhigh and Sonnet 0.025; Opus and Haiku stay within the error bars; max is no better than xhigh and costs 2.5 to 12 times as much" src="docs/img/results-sweep-light.png">
</picture>

The four Claude 5.5 models also ran at every effort level on 600 comics weighted towards hard
ones; `max`, by far the most expensive level, ran on the first 200 of them (Haiku on all 600). A
point there is the model's all-comics score at `medium` plus its paired difference to `medium` on
the sweep comics, so the luck of the subset cancels out; `max` is chained the same way to `xhigh`.

| Model | low | medium | high | xhigh | max |
|---|---|---|---|---|---|
| Haiku 5.5 | 0.642 · $0.41 | 0.648 · $0.51 | 0.652 · $0.59 | **0.662** · $0.96 | 0.653 · $11.0 |
| Sonnet 5.5 | 0.700 · $4.57 | 0.702 · $4.65 | 0.713 · $4.97 | **0.727** · $9.30 | 0.701 · $99.6 |
| Opus 5.5 | 0.725 · $9.88 | 0.734 · $12.3 | 0.739 · $13.3 | 0.742 · $16.4 | **0.753** · $79.0 |
| Fable 5.2 | 0.869 · $20.0 | 0.863 · $21.7 | 0.886 · $28.4 | **0.903** · $40.5 | 0.890 · $101 |

Quality · list price of 1000 comics; bold is the best level of each model.

- **Only Fable 5.2 clearly profits from thinking longer.** From `medium` to `xhigh` it gains
  0.040 ± 0.009, and each step counts on its own (`high` +0.023 ± 0.006, `xhigh` +0.017 ± 0.007).
- **Sonnet 5.5 gains 0.025 ± 0.009 at `xhigh`** for twice the price of `medium`, which brings it
  level with Sonnet 4.6 and Opus 5.5 at `medium` for less money.
- **Opus 5.5 and Haiku 5.5 barely move.** From `medium` to `xhigh` Opus gains 0.008 ± 0.007 and
  Haiku 0.014 ± 0.012; `low` is within 0.01 of `medium` for every model.
- **`max` is a bad deal here.** It costs 2.5–12× as much as `xhigh` and is not clearly better for
  any model (Opus: +0.011 ± 0.007). Long reasoning also runs into the 64k-token output cap: 22% of
  Haiku's and 14% of Sonnet's answers are cut off and count as random guesses, which is why both
  score lower at `max` than at `xhigh`.
- **Best buys:** Fable 5.2 beats every other model at every effort, even at `low` (0.869 for $20
  per 1000 comics); its best level is `xhigh` (0.903 for $41). At the cheap end, Haiku 5.5 at
  `medium` scores 0.648 for $0.51.

## How it works

```mermaid
flowchart LR
    A["1794 xkcd comics<br/>cut into panels"] --> B["fixed random shuffle<br/>per comic"]
    B --> E["all comics<br/>every model, default effort"]
    E --> D["difficulty strata<br/>panel count × tercile"]
    D --> F["sweep subset<br/>every reasoning effort"]
    E --> G["full-dataset scores<br/>and weighted estimates"]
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
3. **All comics, then a difficulty-weighted subset.** Every model answers all 1794 comics at effort
   `medium`. The reasoning-effort sweep costs up to 50× more per comic at `max`, so it runs on
   a subset: the models' mean loss is a comic's difficulty, comics are grouped by panel count ×
   difficulty tercile, and hard groups are sampled up to ~3× denser than easy ones, since what every
   model solves says little about effort. Each sampled comic carries the weight `N_h / n_h`,
   so the weighted mean is an unbiased estimate of the full-dataset score with a standard error,
   whatever comics were picked. A sweep point is the `medium` score on all comics plus the weighted
   paired difference to `medium` on the subset. Subsets are nested: a bigger subset contains a
   smaller one, so any model can be topped up with more comics later without re-running what it
   already has.
4. **Cost.** Every answer records its tokens, reasoning tokens and price. The x axis of the chart is
   the list price of 1000 comics, so models are compared at list price even though the run itself
   uses the discounted batch tariff.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dataset-dark.png">
  <img alt="Bar chart: 551 comics with 2 panels, 263 with 3, 514 with 4, 299 with 5-6, 104 with 7-9, 63 with 10 or more" src="docs/img/dataset-light.png">
</picture>

Panels were cut with [Kumiko](https://github.com/njean42/kumiko). Comics where the strong screeners
agree on the same "wrong" order are listed for a manual check: usually a bad cut or reading order.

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
- runs Claude models on the Claude API (Message Batches, images inline) and any other model through
  OpenRouter (`sync`, `flex` or `batch`), resumes interrupted runs and keeps a budget across runs;
- serves panels from the [`panels`](https://github.com/KindYAK/vllm-comics-benchmark/tree/panels)
  branch under content-hash names, because OpenRouter's Batch API takes images only by URL and a
  name must not reveal the panel position.

## Related work

**To our knowledge, this is the first benchmark built for exactly this setting: restoring the
order of shuffled comic panels with LLMs.** It went public on **2024-10-23** with GPT-4o and
GPT-4o-mini runs. Ordering shuffled image sequences is an older idea, and earlier multi-image
benchmarks include ordering among many tasks; comic-specific panel reordering for multimodal LLMs
took off in 2025.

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

## Quickstart

```bash
git clone https://github.com/KindYAK/vllm-comics-benchmark.git && cd vllm-comics-benchmark
poetry install
ant auth login        # Claude API sign-in (https://platform.claude.com), or set ANTHROPIC_API_KEY
# OpenRouter models (role:extra) also need OPENROUTER_API_KEY in .env

python run.py --model role:core --limit 5 --dry-run                  # what it would cost
python run.py --model role:core --limit 5 --budget 200               # 0 · smoke test (batch)
python run.py --model role:sweep --effort sweep --limit 5 --budget 200
python run.py --model role:core --no-wait --budget 200               # 1 · every model, all comics
python run.py --model role:screen --no-wait --budget 200             #     screeners at their own effort
python run.py --collect                                              #     wait for batches
python make_subset.py                                                # 2 · difficulty -> subsets/frontier.json
python run.py --model role:sweep --effort sweep --subset subsets/frontier.json --no-wait --budget 200
python run.py --collect                                              # 3 · the effort sweep
python aggregate.py && python docs/make_figures.py                   # summary.csv, paired.csv, figures
```

Re-running a command resumes it and retries failed comics. `--dry-run` prints what would run and
its estimated cost without sending anything. `--budget 200` refuses a call when the money already
spent (all result files), the batches still running and this call's estimate would together pass
$200; `--max-cost 10` caps a single call. Estimates use measured
token counts once a (model, effort) has 5 answers. After the smoke test, check in `results/raw/` that answers parse and that `reasoning_tokens` change with the
effort. The panel images (`data/xkcd/<comic>/panel_k.jpg`) are not in the main branch; the
[`panels`](https://github.com/KindYAK/vllm-comics-benchmark/tree/panels) branch has them under hashed
names, mapped in [`data/panel_urls.json`](data/panel_urls.json).

<details>
<summary><b>Repository layout</b></summary>

| Path | |
|---|---|
| [`bench/data.py`](bench/data.py) | comics, panels, the per-comic shuffle |
| [`bench/prompt.py`](bench/prompt.py) | prompt and answer parsing |
| [`bench/anthropic_api.py`](bench/anthropic_api.py) | Claude API: request parameters, streamed calls, Message Batches |
| [`bench/client.py`](bench/client.py) | OpenRouter request body, sync and flex calls, result records |
| [`bench/batch.py`](bench/batch.py) | OpenRouter Batch API: submit, poll, results |
| [`bench/registry.py`](bench/registry.py) | models, lines, tiers, tariffs, prices, efforts, roles |
| [`bench/metrics.py`](bench/metrics.py) | loss and the stratified estimator |
| [`bench/estimate.py`](bench/estimate.py) | token and cost estimates, calibrated from results |
| [`run.py`](run.py) | run models: resume, cost guard, batches |
| [`make_subset.py`](make_subset.py) | difficulty-stratified subsets and suspicious comics |
| [`aggregate.py`](aggregate.py) · [`plot.py`](plot.py) | summary table, paired differences, a quick chart |
| [`results/`](results) | every answer (`raw/`), [`summary.csv`](results/summary.csv), [`paired.csv`](results/paired.csv) |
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
