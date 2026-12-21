# ⚽ FPL AI Bot

A Fantasy Premier League assistant that runs entirely on your Mac. It pulls live data from the
FPL API, computes legal, affordable transfers and a captain pick in code, and uses a local LLM
(via [MLX](https://github.com/ml-explore/mlx)) to explain them and answer questions about your squad.

## 🚀 Features

* **Your actual squad:** loads your team by FPL Team ID, including bank and real selling prices
  (FPL's half-of-the-rise rule, using your public transfer history). Free Hit squads revert correctly.
* **Transfers computed, not guessed:** every suggestion is the same position, affordable from bank +
  selling price, within the 3-per-club limit, available to play, and gains projected points.
  The plan and captain are shown as a code-rendered table above the answer, so every price,
  projection and gain you act on comes from code; the LLM only explains the picks.
* **Fixture-aware projections:** points over the next 3 gameweeks from form and points-per-game,
  scaled by each fixture's difficulty, with doubles, blanks, injuries and suspensions handled.
* **Grounded answers:** opponents, prices, stats and each player's availability (FPL's status and
  news: injuries, suspensions, departures) are injected into the prompt, and the model is told to
  decline when the answer isn't in its context.
* **Clean reasoning-model output:** the chain of thought is hidden; you see a progress line, then the
  answer. Running out of tokens or a truncated answer is reported, not shown as a broken reply.
* **Measurable:** an offline eval harness scores any model on your frozen squad (see [Evals](#-evaluating-models)).

## 🧠 How it works

```
FPL API ──► pipeline/api.py ──► SQLite (players, teams, fixtures, per-gameweek stats)
data/raw/historical_gw/*.csv ──► pipeline/historical_*.py ──► SQLite (season summaries, one-time)
SQLite ──► pipeline/vector_db.py ──► FAISS index of player and fixture-run documents

Question ──► route (advice / fixtures / general)
         ──► optimizer.py: transfers + captain            (advice questions)
         ──► player docs by ID + semantic search (FAISS)
         ──► prompt ──► local LLM (MLX) ──► reasoning hidden ──► answer
```

## 🛠️ Requirements

* A Mac with Apple Silicon (MLX does not run elsewhere)
* Memory for the model: ~5 GB for the default DeepSeek-R1-Distill-Llama-8B (4-bit), more for larger models
* [uv](https://docs.astral.sh/uv/) (Python 3.12+; developed with 3.15) and internet access for the FPL API and the first model download

## 📦 Installation

```bash
git clone https://github.com/madhur-guptaa/fpl-ai-bot.git
cd fpl-ai-bot
uv sync            # creates .venv with the locked versions (installs Python 3.15 if needed)
uv run pytest      # tests
```

Dependencies are managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml` lists them and
`uv.lock` pins exact versions. Add one with `uv add <package>`; upgrade everything with
`uv lock --upgrade && uv sync` (or one package with `uv lock --upgrade-package mlx-lm`).

## 🏃 Usage

```bash
uv run main.py
```

| Option | What it does |
|---|---|
| 1. Full Setup | Refresh live data, build historical tables (first run only), rebuild the knowledge base, launch the UI |
| 2. Refresh Data Only | The same without launching the UI. Run before each gameweek |
| 3. Launch UI Only | Use the data you already have |

In the web UI, enter your **FPL Team ID** (the number in the URL of your team's Points page on the
FPL site) and click **Load My Team**. Then ask things like:

* "Help me with transfers this week."
* "Who should I captain?"
* "Who does Saka play next, and is it a hard game?"
* "Which teams have the easiest fixtures over the next three gameweeks?"

The first launch downloads the LLM from Hugging Face (several GB).

## ⚙️ Configuration

Everything is in `config.py`:

| Setting | Default | Notes |
|---|---|---|
| `MODEL_NAME` | `mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit` | Any MLX chat model from Hugging Face |
| `MAX_NEW_TOKENS` | `4096` | Reasoning models need room to think *and* answer |
| `TEMPERATURE` / `TOP_P` | `0.6` / `0.95` | DeepSeek's recommended sampling for R1 distills |
| `ENABLE_THINKING` | `None` | `True`/`False` switches reasoning on hybrid models (Qwen3.x, Gemma 4); `None` keeps the model's default |
| `TOP_K_RESULTS` | `10` | Documents retrieved by semantic search per question |

## 🧮 How recommendations are computed

`fpl_bot/optimizer.py` is plain Python, unit-tested in `tests/`:

* **Projection** for each of the next 3 gameweeks: `(form + points-per-game) / 2` × a fixture
  difficulty multiplier (FDR 1 → ×1.25 … FDR 5 → ×0.7) × availability. Injured or suspended
  players score 0 next gameweek and 50% after; doubtful players 50% next gameweek. FPL's own
  `ep_next` is not used: in the live API it equals form for almost every player.
* **Free transfers:** replayed from your public history (+1 per gameweek, up to 5 banked; Wildcard
  and Free Hit weeks keep the count).
* **Transfers:** a plan that uses up to your free transfers. Each step takes the affordable,
  same-position, available replacement (within 3 per club) that most raises the projected points of
  your **best starting XI**, so upgrading a player who'd sit on the bench counts for little. It stops
  when no move gains at least 2 points over the 3 gameweeks (better to bank the transfer) and never
  suggests a hit. With one free transfer, two alternatives are offered too.
* **Captain:** the highest projected scorer for the next gameweek in the squad after the transfers.

Known limits: transfers made since the last deadline and one-off free-transfer top-ups aren't visible
in the public API; the projection uses points only (not xG/xA) and hasn't been backtested; the plan is
greedy, one move at a time, rather than a full search.

## 📊 Evaluating models

The `evals/` harness freezes your data and squad, asks every model the same questions, and scores
the answers automatically: names and numbers must come from the context, the computed transfer and
captain must be presented, unanswerable questions must be declined, and so on.

```bash
uv run python -m evals.snapshot --team-id <your team id> --name gw15
uv run python -m evals.run --snapshot evals/snapshots/gw15 --repeats 3 --model mlx-community/Qwen3.5-9B-4bit
uv run python -m evals.report evals/results/gw15__*.json --failures
```

See [`evals/README.md`](evals/README.md) for the cases and checks. Snapshots and results contain your
squad, so they are git-ignored.

### Results so far

Each run: 9 questions × 3 samples = 27 answers per model. M5 Pro 24 GB, mains power. Three test sets:
your squad before GW15 and GW16, and the overall leader's squad before GW15.

**Head to head** (GW16 + leader's squad, 54 answers each, current planner and checks):

| Model | All checks passed | Ran out of tokens | Numbers grounded | Advice answer, median | Lookup, median |
|---|---|---|---|---|---|
| **DeepSeek-R1-Distill-Llama-8B** (default) | 93% | 0 / 54 | 96% | **19 s** | 8 s |
| Gemma-4-26B-A4B, 8,192-token budget | **98%** | 1 / 54 | **100%** | 83 s | 8 s |

**Wider field** (GW15, your squad, 4,096-token budget, earlier planner):

| Model | All checks passed | Ran out of tokens | Numbers grounded | Median s / answer |
|---|---|---|---|---|
| **DeepSeek-R1-Distill-Llama-8B** | **93%** | 0 / 27 | 96% | 10.3 |
| Gemma-4-26B-A4B | 85% | 4 / 27 | 100% | 15.0 |
| Qwen3.5-9B, thinking off | 85% | 0 / 27 | 89% | 9.8 |
| Qwen3.5-9B, thinking on | 33% | 18 / 27 | 100% | 81.1 |

R1 stays the default: fast, never truncated, and it fits in memory alongside other apps. Gemma with
an 8,192-token budget is the most faithful (no invented numbers in 54 answers) but takes about
1.5 minutes per advice answer and needs ~15 GB of free GPU memory; set `MODEL_NAME` and
`MAX_NEW_TOKENS` in `fpl_bot/config.py` to use it. Qwen3.5 invents numbers with thinking off and
rarely finishes with it on. Samples are small: a few points' difference is noise.

**Grounding changes** (R1, GW16 + leader's squad, 54 answers; old prompt rescored with today's
checks). The plan table is now rendered by code, the model only explains it, the squad list
carries status and news, and the prompt's example has no numbers to copy. `numbers_attributed`
is the stricter check: each number must belong to the player it is written next to.

| Prompt | All checks passed | Numbers grounded | Numbers attributed | Advice answer, median |
|---|---|---|---|---|
| Before (model writes the plan) | 80% | 93% | 81% | 19 s |
| **After** | **94%** | **100%** | **98%** | **18 s** |

The one remaining attribution error quotes a teammate's form. Descriptive words ("tough
fixture" for difficulty 3) are not checked yet.

## 🗂️ Project structure

```
main.py                     menu: refresh data, build the knowledge base, launch the UI
fpl_bot/
  config.py                 paths and settings
  assistant.py              Gradio UI, prompt building, model service, streaming
  optimizer.py              projections, transfer plan, captain
  prompts.py                system prompts and the (fictional) few-shot example
  utils.py                  FPL API access, gameweek logic, squad loading, retrieval, reasoning filter
  pipeline/
    api.py                  live data ETL
    historical_data.py      historical seasons ETL (per-gameweek CSVs)
    historical_summary.py   per-player season summaries
    vector_db.py            builds the FAISS knowledge base
evals/                      offline evaluation harness (see evals/README.md)
collector/                  Docker service that saves raw FPL API data every gameweek (see collector/README.md)
tests/                      unit tests: uv run pytest
data/
  raw/                      source data, tracked: historical_gw/ (per-gameweek CSVs, 2020-21 on),
                            FPL_historical_statistics.csv (2016-17 on, not used by the app yet)
  fpl_data.db, index/, logs/  generated, git-ignored
pyproject.toml, uv.lock     dependencies (uv)
```

## 📄 License

See [LICENSE](LICENSE).
