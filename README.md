<div align="center">

# 🗂️ LLM Comics Benchmark

**Can a vision LLM put shuffled comic panels back in order?**

1794 xkcd comics · 7305 panels · Claude 4.x, 5 and 5.5 · quality vs cost and reasoning effort

[![python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![comics](https://img.shields.io/badge/comics-1794-257de0)](#how-it-works)
[![runs via](https://img.shields.io/badge/runs%20via-Claude%20API%20%C2%B7%20OpenRouter-6566F1)](https://platform.claude.com/docs/en/build-with-claude/batch-processing)
[![code license](https://img.shields.io/badge/code-CC%20BY%204.0-00b894)](LICENSE)
[![data](https://img.shields.io/badge/comics-xkcd%20CC%20BY--NC%202.5-9c9c9c)](https://xkcd.com/license.html)

[How it works](#how-it-works) · [v2](#v2-why-the-2024-numbers-are-void) · [Related work](#related-work) ·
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

## How it works

```mermaid
flowchart LR
    A["1794 xkcd comics<br/>cut into panels"] --> B["fixed random shuffle<br/>per comic"]
    B --> C["screening on all comics<br/>small and strong models"]
    C --> D["difficulty strata<br/>panel count × tercile"]
    D --> E["core subset<br/>every model, default effort"]
    D --> F["frontier subset<br/>reasoning-effort sweep"]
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
   standard error, whatever the screeners were. Subsets are nested: the sweep subset is part of
   the core one, and a bigger core contains a smaller one, so any model can be topped up with more
   comics later without re-running what it already has.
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
python run.py --model role:core --limit 5 --budget 175               # 0 · smoke test (batch)
python run.py --model role:sweep --effort sweep --limit 5 --budget 175
python run.py --model role:screen --budget 175                       # 1 · screening, all comics
python make_subset.py                                                #     -> subsets/core.json, frontier.json
python run.py --model role:core --subset subsets/core.json --no-wait --budget 175                    # 2
python run.py --model role:sweep --effort sweep --subset subsets/frontier.json --no-wait --budget 175  # 3
python run.py --collect                                              # wait for batches
python aggregate.py && python plot.py                                # summary.csv, chart
```

`--dry-run` prints what would run and its estimated cost without sending anything. `--budget 175`
refuses a call when the money already spent (all result files), the batches still running and this
call's estimate would together pass $175; `--max-cost 10` caps a single call. Estimates use measured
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
| [`aggregate.py`](aggregate.py) · [`plot.py`](plot.py) | summary table and the cost-vs-quality chart |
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
