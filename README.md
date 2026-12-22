<div align="center">

# 🗂️ LLM Comics Benchmark

**Can a vision LLM put shuffled comic panels back in order?**

1794 xkcd comics · 7305 panels · 9 Claude models, 19 Chinese and open-weight ones · quality vs cost and reasoning effort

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

Every Claude model answered all 1794 comics at reasoning effort `medium` (Haiku 4.5 has no effort setting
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
  per 1000 comics); its best level is `xhigh` (0.903 for $41). The cheap end belongs to the
  open-weight models below.

### Chinese and open-weight models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/results-open-dark.png">
  <img alt="Quality against cost of 1000 comics for 28 models. The best value for money runs from GLM-5.3 Flash, Qwen4 35B and Mistral 5 Flash at about 30 cents through Gemma 4 with thinking, DeepSeek V4.1 Flash at $2.8 and Qwen4 Max at $4.4 to Claude Fable 5.2 at $22" src="docs/img/results-open-light.png">
</picture>

Nineteen models from thirteen labs, one point each (two for Gemma 4), through [OpenRouter](https://openrouter.ai): the
newest models that accept images, large and small, at effort `medium` where the model has the
setting and in its default mode otherwise. All but Qwen4 Max and the two Seed models are open-weight.

| Model | Lab | Quality ± SE | Exact order | $ per 1000 comics | Reasoning tokens | Comics |
|---|---|---|---|---|---|---|
| Hunyuan HY4 | Tencent | 0.758 ± 0.026 | 55% | $12.1 | 8,970 | 199 |
| MiniMax M4 | MiniMax | 0.756 ± 0.018 | 53% | $16.6 | 3,429 | 200 |
| Seed 2.1 Turbo | ByteDance | 0.753 ± 0.022 | 57% | $27.1 | 8,390 | 200 |
| Qwen4 Max | Alibaba | 0.750 ± 0.011 | 54% | $4.39 | 545 | 600 |
| **DeepSeek V4.1 Flash** | DeepSeek | **0.739** ± 0.006 | 54% | $2.76 | 3,868 | 1794 |
| Mistral Large 4 | Mistral | 0.722 ± 0.017 | 44% | $21.9 | 9,132 | 200 |
| Qwen3.8 27B | Alibaba | 0.717 ± 0.012 | 46% | $2.99 | 971 | 600 |
| Gemma 4 31B thinking | Google | 0.710 ± 0.011 | 48% | $0.95 | 1,337 | 600 |
| Kimi K3.1 Pro | Moonshot | 0.709 ± 0.009 | 49% | $4.11 | 219 | 600 |
| Step-5 | StepFun | 0.692 ± 0.024 | 44% | $2.96 | 315 | 200 |
| Mistral 5 Flash | Mistral | 0.687 ± 0.006 | 42% | $0.34 | 826 | 1794 |
| MiMo V2.6 Pro | Xiaomi | 0.686 ± 0.018 | 44% | $4.07 | 3,721 | 200 |
| Gemma 4 31B | Google | 0.685 ± 0.006 | 43% | $0.35 | 0 | 1794 |
| GLM-5.4 | Z.ai | 0.678 ± 0.025 | 44% | $2.02 | 49 | 200 |
| Qwen4 35B-A3B | Alibaba | 0.670 ± 0.006 | 41% | $0.27 | 1,355 | 1794 |
| Nemotron 3.5 Super VL | NVIDIA | 0.660 ± 0.006 | 38% | $2.45 | 3,729 | 1794 |
| GLM-5.3 Flash | Z.ai | 0.659 ± 0.007 | 38% | $0.27 | 95 | 1794 |
| Seed 2.0 Mini | ByteDance | 0.643 ± 0.006 | 36% | $1.72 | 2,523 | 1794 |
| MiniMax M3.1 Flash | MiniMax | 0.635 ± 0.007 | 35% | $2.12 | 2,231 | 1794 |
| Llama 4 Maverick | Meta | 0.570 ± 0.007 | 26% | $0.64 | 0 | 1794 |

- **DeepSeek V4.1 Flash plays at Opus level for a quarter of the price.** On all 1794 comics it is
  level with Opus 5.5 (+0.005 ± 0.007) and Opus 5 (−0.008 ± 0.007) at $2.76 against $12.3 and $15.0.
  Qwen4 Max is level with it (−0.002 ± 0.014).
- **Only Fable 5.2 gets past 0.76.** The expensive newcomers do not: on the same 200 comics
  HY4, MiniMax M4 and Seed 2.1 Turbo score 0.02–0.03 *below* DeepSeek (within the error, ± 0.02–0.03),
  at 4–10× its price.
- **At the cheap end Haiku 5.5 is beaten on both axes.** Mistral 5 Flash (+0.040 ± 0.008),
  Gemma 4 31B (+0.037 ± 0.007) and Qwen4 35B-A3B (+0.023 ± 0.008) are better and cost less. The first
  two match Sonnet 5, which costs 14× more.
- **A flagship is no guarantee.** Kimi K3.1 Pro, GLM-5.4, Step-5 and MiMo V2.6 Pro trail DeepSeek by
  0.04–0.10 on the same comics. GLM-5.4 hardly reasons here: 49 tokens per comic on average.
- **Thinking helps Gemma, more thinking does not help DeepSeek.** Switched on, reasoning lifts Gemma 4
  by 0.024 ± 0.012 for 2.7× the price. DeepSeek at `high` scores the same as at `medium`
  (+0.000 ± 0.012, 600 comics).

How far to trust the points: the *Comics* column says how many each model answered, always the first
200 or 600 of the ranking behind the sweep subset, or all of them. For the 18 models that ran on
everything, an estimate from those 200 comics alone misses the full score by 0.019 (root mean
square) and by 0.044 at worst, mostly upwards for strong models. So compare 200-comic points
through the paired differences on the same comics in [`results/paired.csv`](results/paired.csv).

Cost is OpenRouter's catalog price on 2026-12-22, retries included. Except in a five-comic smoke test, requests went to the cheapest
provider that does not declare 4-bit weights (HY4: Tencent's own endpoint), so the actual charge
can differ from the catalog; every answer in `results/raw` records both, and its provider. Llama 4 Maverick's
provider takes at most 10 images, so the 49 comics with more panels count as random guesses.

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
3. **All comics, then a difficulty-weighted subset.** Every Claude model answers all 1794 comics at
   effort `medium`; the open-weight ones answer all of them, or the first 600 or 200 of the ranking below. The reasoning-effort sweep costs up to 50× more per comic at `max`, so it runs on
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
# OpenRouter models (role:open, role:extra) need OPENROUTER_API_KEY in the environment or .env

python run.py --model role:core --limit 5 --dry-run                  # what it would cost
python run.py --model role:core --limit 5 --budget 200               # 0 · smoke test (batch)
python run.py --model role:sweep --effort sweep --limit 5 --budget 200
python run.py --model role:core --no-wait --budget 200               # 1 · every model, all comics
python run.py --model role:screen --no-wait --budget 200             #     screeners at their own effort
python run.py --collect                                              #     wait for batches
python make_subset.py                                                # 2 · difficulty -> subsets/frontier.json
python run.py --model role:sweep --effort sweep --subset subsets/frontier.json --no-wait --budget 200
python run.py --collect                                              # 3 · the effort sweep
python run.py --model role:open --subset subsets/pilot200.json --budget 50   # 4 · open models, 200 comics each
python aggregate.py && python docs/make_figures.py                   # summary.csv, paired.csv, figures
```

Re-running a command resumes it and retries failed comics. `--dry-run` prints what would run and
its estimated cost without sending anything. `--budget 200` refuses a call when the money already
spent on the same account (Claude API or OpenRouter), the batches still running and this call's estimate would together pass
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
