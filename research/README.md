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

Data comes from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) and
[olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights), read from their commit history.
Credit both, and don't republish the data.
