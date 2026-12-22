# Plan: a small LLM that makes FPL decisions

Status: agreed 2026-12-22. Phases 1 (dataset) and 2 (simulator, baselines) are built and pass their gates;
results are in `research/README.md`.

Agreed: no chips in version 1, decisions judged over three gameweeks, and if a simple statistical model
does as well as the LLM, we use that and stop.

## 1. Goal

**Question:** can a small, locally run LLM make better FPL decisions than an optimiser, by using
information the optimiser can't read, mainly injury and team news?

**Approach:** code builds a short list of legal plans. The LLM picks one. Training rewards it for points
gained over the optimiser's own first choice.

| Part | Done by | Why |
|---|---|---|
| Squad rules, budget, prices | Code | Small models get these wrong; code doesn't |
| Points projection | Code (a statistical model) | Numbers in, number out |
| Short list of plans | Code (the optimiser) | Every option is legal by construction |
| **Choosing the plan and captain** | **LLM** | News, context and doubt are where it might add something |
| Explaining the choice | LLM, with numbers written by code | Already works in the app |

**Success:** on seasons never used for training, the LLM's choices score more than the best non-LLM
method, by more than chance explains. "No, it doesn't" is an acceptable result.

**Not in scope for version 1:** choosing chips, points hits (-4), picking the GW1 squad, live
in-gameweek decisions, and changes to the Gradio app.

## 2. What we already know

### Data

I checked these sources on 2026-12-22.

| Season | Source of dated player data | Gameweeks with a copy before the deadline | xG | Use |
|---|---|---|---|---|
| 2020-21 | vaastav commit history | 36 of 38 | no | train |
| 2021-22 | vaastav commit history | 38 of 38 | no | train |
| 2022-23 | vaastav commit history | 35 of 37 (GW7 was postponed) | part of the season | train |
| 2023-24 | vaastav commit history | 37 of 38 | yes | validation |
| 2024-25 | vaastav commit history | 35 of 38 | yes | development test |
| 2025-26 | FPL-Core-Insights commit history | 38 of 38 | yes | **final test** |
| 2026-27 | FPL-Core-Insights, then our collector from GW17 | in progress | yes | **final test, live** |

- The copies sampled in 2020-21 to 2025-26 have prices, status, news text, chance of playing, form and
  ownership.
- The vaastav copies are typically 34 to 53 hours old at the deadline, so late team news is missing.
- The FPL-Core-Insights copies are typically about 5 hours old, so the final test sees fresher news than
  the training data does.
- Our collector records from three hours before each deadline, but only from GW17.
- vaastav's code is MIT licensed, and its author says the data belongs to FPL and Understat.
  FPL-Core-Insights has no licence. We credit both, don't republish their data, and ask the
  FPL-Core-Insights owner before publishing a paper.

### How noisy the game is

I simulated one transfer per week for 22,500 random squads over 150 gameweeks (2020-21 to 2024-25),
using a projection like the app's. Points are what the transfer gained over the next three gameweeks.

| Choice | Average points gained |
|---|---|
| Optimiser's first pick | 7.2 |
| Average of its top 10 | 3.9 |
| Best of its top 3, with hindsight | 13.1 |
| Best of its top 10, with hindsight | 17.2 |

What this means:

- **The optimiser's ranking is already useful.** Picking at random from its list would be much worse.
- **There is room above it, but most of that is luck.** Nobody can reach 17.2 in advance.
- **One squad tells us almost nothing.** The gap between first and second pick swings by about 12 points
  (standard deviation) for a single squad, and about 1.9 once averaged over 150 squads in a week.
- **More squads don't fix this.** Squads in the same week share the same matches, so what counts is the
  number of gameweeks.

The smallest improvement we could reliably detect (80% power), per decision:

| Test data | Gameweeks | Smallest detectable gain |
|---|---|---|
| 2025-26 only | 38 | about 0.9 points |
| 2025-26 and 2026-27 GW1-16 | 54 | about 0.7 points |
| Both full seasons | 76 | about 0.6 points |

These treat weeks as independent. Three-gameweek windows overlap, so the true figures could be up to
about 1.7 times larger. As a guide, 1 point per decision is at most about 35 points a season.

These figures are approximate: real squads are better than random ones, and it counts straight
player-for-player swaps, not the effect on the starting XI. Phase 2 repeats this properly.

## 3. Main risks

| Risk | How we handle it |
|---|---|
| **The news adds little.** FPL news is short ("Hamstring injury - 75% chance of playing") and the 75% is already a number the optimiser can use | Test this first (gate 3). If FPL news isn't enough, try dated articles before any training |
| **Seeing the future.** Final files contain rescheduled fixtures and post-match values | Use only copies dated before the deadline, including for fixtures. Never use the `xP` column, which its author warns may contain post-match information. Automated tests for this |
| **The model remembers past seasons** | Hide player and club names in training and testing. Compare hidden and real names. Choose a base model released before most of the final test |
| **Overfitting:** only about 109 training gameweeks | Few settings to tune, early stopping on validation, no repeated looks at the final test |
| **Lucky rewards** | Train on a less noisy reward; judge on real points (section 7) |
| **A simple model does just as well** | It is one of the baselines the LLM must beat |

## 4. Phase 1: dataset

Build one table per gameweek showing what a manager could see before the deadline.

1. Download the dated copies of `players_raw.csv` and `fixtures.csv` for each gameweek: the last commit
   before the deadline and after the previous gameweek's results.
2. Do the same for 2025-26 and 2026-27 from FPL-Core-Insights. **Check when each copy was taken.** Its
   per-gameweek rows may be written after the matches, in which case we use the commit history.
3. Work out deadlines. For past seasons: 90 minutes before the first kick-off, checked against known ones.
4. For the few gameweeks with no copy, use the previous one and mark the week. Report results with and
   without marked weeks.
5. Add results from the per-gameweek files: points, minutes, goals, bonus.
6. Save as Parquet or SQLite under `data/research/`, ignored by git, with a script that rebuilds it.

**Tests:** no copy is later than its deadline; season totals match FPL's; prices move in small steps;
player IDs match across files; no result column is available to the decision code.

**Gate 1:** at least 95% of gameweeks in 2020-21 to 2025-26 are usable. If 2025-26 timing can't be
trusted, it is dropped as the final test and 2026-27 carries that role alone.

## 5. Phase 2: simulator and baselines

### Simulator

A small Python module: give it a squad, bank, free transfers and a plan, and it returns points and the
next state.

- Rules by season: free transfers bank up to 2 until 2023-24 and up to 5 from 2024-25. One-off changes
  (such as unlimited transfers around the 2022 World Cup, and defensive contribution points from
  2025-26) are checked against FPL's published rules.
- Selling price keeps half of any rise, rounded down, as in `optimizer.selling_price_tenths`.
- Automatic substitutions, captain and vice-captain, blank and double gameweeks.
- Chips are never played, by any method, so the comparison is fair. This differs from my earlier
  message, which included chips: they add rules that vary by season and are only used a few times a year.

**Check:** replay real managers from the collector (200 followed since GW16) and match their official
points exactly, leaving out chip weeks.

### Squads

- Random legal squads weighted by ownership, so they look like real ones.
- About 200 per gameweek. More adds little, as shown above.
- A set of real squads from the collector for the live season.
- From phase 3, also squads the planner has already managed for some weeks. Random squads have more weak
  players, so they may overstate what a good transfer is worth.

### Two ways to score

1. **Single decision:** points over the next three gameweeks from one choice. Main measure, least noisy.
2. **Full season:** play every gameweek from the same starting squads. Closer to the real game, noisier.

### Baselines

| # | Method | Shows |
|---|---|---|
| B0 | No transfers | the floor |
| B1 | Current app planner | where we are now |
| B2 | FPL's own expected points (`ep_next`) with our planner | whether our projection is any good |
| B3 | Better projection with our planner | the best optimiser alone |
| B4 | A small statistical model choosing from the same top 10, including status and chance of playing (built in phase 3, with the option lists it needs) | whether an LLM is needed at all |
| B5 | Perfect hindsight | the ceiling |

B3 is a gradient-boosted model using minutes, xG and xA where available, fixtures, home or away, price
and chance of playing. scikit-learn is enough, so no new dependency.

**Gate 2:** B1 or B3 clearly beats B0 on 2023-24. If B3 beats B1, it goes into the app straight away,
whatever happens later.

## 6. Phase 3: is there anything for an LLM to add?

No training yet. This is the cheap test that decides whether to continue.

**The choice given to the model:** the optimiser's top options (up to 10, each for a different outgoing
player) plus "save the transfer". For each: status, news, form, minutes, xG and xA, fixtures, price and
projection. Names are replaced by codes such as "Midfielder A, Club 3". The model answers with one
letter. The captain is a separate choice from the top 3.

**Tests on 2023-24, with an untrained model:**

| Version | Compared with | Tells us |
|---|---|---|
| With news | Without news | does the text help? |
| With news | News shuffled between players | is it really reading it? |
| With news text | Only the chance-of-playing number | does text beat the number? |
| Real names | Hidden names | how much is memory? |
| Short reasoning first | Straight answer | is reasoning worth its cost? |

Option order is shuffled, because models tend to favour certain positions.

**Models:** the code talks to any OpenAI-compatible API, set by a base URL, key and model name in a
git-ignored `.env`. The same code then runs:

| Where | Used for |
|---|---|
| Hosted API, any model | A ceiling: if a top model gains nothing from the news, a small one is unlikely to |
| The server's GTX 1080 Ti (11 GB) | Small models, long unattended runs |
| This Mac (M5 Pro, 24 GB) | Small models, training |

- Test one strong hosted model and two small ones of about 4B and 9B. Qwen3.5-9B 4-bit already runs on
  this Mac.
- Hosted models are the most likely to remember past seasons, so hidden names matter most there.
- Only public player data is sent, never your team ID or squad.
- About 20 squads per gameweek is enough here (about 740 questions per version), because more squads add
  little. I would estimate the cost and ask before any paid run.

**Richer news, if FPL's isn't enough:** dated press articles, for example from the Guardian's content
API. You would need to get a key, and we would check its terms and how well it covers team news first.

**Gate 3:** continue to training only if, on 2023-24, either the LLM or B4 beats the optimiser's first
pick by at least 0.5 points per decision, with an 80% confidence interval above zero, **and** the version
with news beats the one without.

- Only B4 passes: use B4 in the app and skip LLM training.
- Neither passes: stop, and write up why.

## 7. Phase 4: training

**We can score every option, not just the one chosen,** because picks don't affect matches. That makes a
much simpler method than usual RL possible.

**Step A: train without reasoning, on this Mac.**
- The model outputs probabilities over the options. We know the reward of each, so we can directly
  increase its expected reward. No sampling or guessing is needed.
- LoRA (training a small add-on, not the whole model) with MLX on the 24 GB M5 Pro. This needs the model's
  weights, so it can't be done through a general chat API.
- The result runs on the Mac or the 1080 Ti, behind the same OpenAI-compatible interface.
- About 109 gameweeks x 200 squads gives roughly 22,000 examples, but only 109 independent weeks.
- We stay close to the optimiser's ranking at first, and stop early based on 2023-24.

**Step B: add reasoning with GRPO, only if** step A works **and** reasoning helped in phase 3. This
needs sampling many answers per question, which is slow. We try the 1080 Ti first, with a model of about
4B or smaller. The card is from 2017: it lacks bfloat16, and recent PyTorch builds have dropped it, so the
first task is checking that a training setup works on it at all. A rented GPU is the fallback, and I would
ask before spending money.

**Reward:** points over the next three gameweeks, minus the optimiser's first pick. Two versions compared
on validation:
1. Real points, with extreme values capped.
2. Expected points worked out from actual minutes, xG, xA and clean-sheet chances. Less luck, but xG is
   missing from our files before 2022-23 and would need Understat data.

**Known failure:** a [2025 paper on RL for forecasting](https://arxiv.org/abs/2505.17989) reports
overconfidence and training collapse with standard GRPO. We watch how often the model leaves the
optimiser's first pick, how confident it is, and whether it always chooses the same position.

**Gate 4:** the trained model beats B3, B4 and its own untrained version on 2024-25. We allow at most
five looks at 2024-25, each written down.

## 8. Phase 5: final test

- **Before running it**, commit the model, prompt, metric and analysis. No changes afterwards.
- Run once on 2025-26, then on 2026-27 as it is played. Live results are the strongest evidence,
  because nobody could have trained on them.
- For live weeks, save each decision before the deadline with a timestamp.
- **Main result:** average points per decision over the best non-LLM baseline, with a 95% confidence
  interval that resamples whole gameweeks, not squads.
- **Also report:** full-season totals, hit rate when it disagrees with the optimiser, results by type of
  news (injury, suspension, transfer, none), captain choices, and speed.
- If the interval includes zero, we say so and give the largest gain we can rule out.

2026-27 can only be completed when the season ends.

## 9. The paper

**Working question:** what does a small LLM add to an optimiser, when both see the same options and only
the LLM reads the news?

| Outcome | Paper |
|---|---|
| Trained LLM wins | A method that works, tested on live data |
| Simple model matches it | Evidence that the text adds little beyond structured data |
| News doesn't help | When text is worth adding to an optimiser, and how to test it cheaply |

The earlier idea, right number but wrong player in explanations, can be a section here or a separate
short paper. Before writing, we do a proper literature search. So far I have only done a few searches and
found [optimiser-based FPL work](https://arxiv.org/abs/2505.02170), [open forecasting](https://arxiv.org/pdf/2508.09992)
and a [2012 RL agent without an LLM](https://ojs.aaai.org/index.php/AAAI/article/view/8259/8118).

## 10. Code layout

```
research/
  dataset/      download dated copies, build weekly tables, leakage tests
  sim/          rules by season, scoring, state changes
  baselines/    B0 to B5
  llm/          option prompts, name hiding, scoring, training
  experiments/  one config and one results file per run
docs/decision-model-plan.md
data/research/  generated, ignored by git
```

- Reuses `fpl_bot/optimizer.py`. Two changes are needed: return the top 10 options with "save", and
  accept any projection. The app's behaviour stays the same.
- One branch and PR per phase.
- Your team ID stays out of all data, code and results. Other managers' IDs aren't published either.

## 11. Order of work

| Step | Produces | Needs you |
|---|---|---|
| 1. Dataset | weekly tables, leakage tests, gate 1 | no |
| 2. Simulator and baselines | first real answer on whether the planner gains points, gate 2 | review results |
| 3. Untrained LLM tests | go or stop, gate 3 | decide; an API key for the hosted model |
| 4. Training | a trained add-on, gate 4 | approve any GPU cost |
| 5. Final test | the headline result | no |
| 6. Paper | draft | co-write |

Steps 1 and 2 are worth doing even if we stop there, because they show whether the app's advice works.

## 12. Still to decide

- Which hosted model to use in phase 3, and a spending limit for it.
- Whether to look for richer news, after gate 3.
