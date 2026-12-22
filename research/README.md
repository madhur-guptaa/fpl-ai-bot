# Research: decision model

Can a small LLM improve on the optimiser by reading the news? The plan is in
[docs/decision-model-plan.md](../docs/decision-model-plan.md).

## Dataset (phase 1)

```
uv run python -m research.dataset.build    # download, then rebuild everything
uv run python -m research.dataset.audit    # gate 1 checks
```

Both files are written to `data/research/`, which git ignores:

- `decisions.sqlite`: what a manager could see before each deadline (`weeks`, `players`, `fixtures`).
- `results.sqlite`: what happened (`results`). Decision code must not open this one.

Things to know:

- `weeks.old_copy = 1` marks weeks where the newest copy is older than the previous deadline, so its prices,
  news and totals are out of date. Report results with and without them.
- In gameweek 1, season totals are last season's (or zeros).
- xG and xA start partway through 2022-23.
- Copies are typically 39 to 54 hours old at the deadline up to 2024-25, and about 5 hours old from 2025-26.

## Simulator and baselines (phase 2)

```
uv run python -m research.sim.check_real 5 10 16      # our scoring against FPL's, for real teams
uv run python -m research.experiments.baselines       # gate 2
uv run python -m research.experiments.threshold       # how large a gain should a transfer need?
```

- `sim/engine.py` has the rules and a fast copy of the app's planner. Tests check that both give the same
  moves. Chips, points hits and one-off rule changes are not modelled.
- Scores matched FPL's official points exactly for 162 of 162 real teams, 54 of them with automatic
  substitutions.
- Code can't load 2025-26 or 2026-27 without saying it is the final test. Only `check_real` does so, and it
  scores real managers' teams, not our methods.

Points gained over making no transfers, 2020-21 to 2023-24, with 95% intervals:

| Method | One transfer, next 3 gameweeks | Full season, per gameweek |
|---|---|---|
| FPL's expected points (B2) | +2.9 [0.8, 5.3] | +9.1 [6.8, 11.7] |
| App planner (B1) | +4.8 [3.0, 6.8] | +11.0 [8.5, 13.6] |
| Points model with the same planner (B3) | +8.2 [6.4, 10.2] | +11.1 [9.2, 13.3] |

- **Gate 2 passes.** On 2023-24 alone, one app transfer gains +6.6 [1.4, 12.8] and one B3 transfer +9.1 [5.7, 12.5].
- **B3 is better on single decisions but not over full seasons.** B3 minus B1 is +3.4 [0.7, 6.1] per
  decision and +0.1 [-1.7, 2.1] per gameweek over a season. The app keeps its own projection for now.
- About 1.7 of B3's 8.2 points come from better lineups and captains, not the transfer.
- The transfer threshold is not the reason. Values from 0.1 to 3.0 give almost the same season totals.
- With hindsight, the best of the top 10 options gains 12.1 more than B3's pick. Most of that is luck, but it
  is the space a better chooser works in.
- Making no transfers for a whole season is a weak baseline, since injured and departed players are never
  replaced. Season totals here are not comparable with real managers', who also have chips.

Data comes from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) and
[olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights), read from their commit history.
Credit both, and don't republish the data.
