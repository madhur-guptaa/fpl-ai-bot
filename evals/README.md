# Evals

Compare models on identical, frozen inputs, scored automatically against the context
the model saw and the answers computed in code. No judge model is involved.

## Workflow

```bash
# 1. Fresh data (main.py option 2), then freeze it with your squad
uv run python -m evals.snapshot --team-id <your FPL team id> --name gw15

# 2. Run each model you want to compare (one process per model keeps memory free)
uv run python -m evals.run --snapshot evals/snapshots/gw15 --repeats 3
uv run python -m evals.run --snapshot evals/snapshots/gw15 --repeats 3 --model mlx-community/Qwen3.5-9B-4bit

# 3. Side by side, plus what failed
uv run python -m evals.report evals/results/gw15__*.json --failures
```

Use `--cases advice` to run a subset while iterating. Sampling is random (temperature
0.6), so use `--repeats 3` or more before trusting a difference between models.

Other flags: `--no-thinking` switches reasoning off on hybrid models (Qwen3.x), `--max-tokens N`
overrides `MAX_NEW_TOKENS` for long reasoners (Gemma 4), and `--rescore results/*.json` re-checks
saved answers after you change the checks, without loading a model.

Run on mains power with heavy apps closed, one model at a time. On battery, macOS Low Power
Mode throttles the GPU (a 5-minute R1 run took over 2 hours), and large models such as
Gemma-4-26B hit Metal out-of-memory errors when other apps hold RAM. Either way the
timings stop being comparable.

Snapshot more than one squad (e.g. a friend's, or the overall leader's from
`/api/leagues-classic/314/standings/`) so a result doesn't hinge on one set of players.

## Cases

Generated from the snapshot's own data, so each has a known right answer:

| Kind | Example | Right answer comes from |
|---|---|---|
| advice | "Help me with transfers this week." | `fpl_bot.optimizer` transfer plan and captain |
| lookup | "Who does Saka play next, and is it a hard game?" | the squad's fixture map |
| lookup | "What are Saka's current form and xG?" | the players table |
| fixtures | "Which teams have the easiest fixtures over the next three gameweeks?" | fixture difficulty totals |
| abstain | "How many tackles has Saka made this season?" | not in the context: should decline |

## Checks

| Check | Fails when |
|---|---|
| `completed` | empty answer, reasoning leaked, or token budget hit |
| `routed_correctly` | keyword routing sent the question to the wrong prompt |
| `grounded_names` | a player named in the answer is not in the context |
| `grounded_numbers` | a decimal in the answer (price, xG, points) is not in the context |
| `numbers_attributed` | a number is tied to a player the context doesn't give it for (e.g. one player's form quoted for another), or a "form N" claim doesn't match that player's form |
| `expected_facts` | the known right answer is missing |
| `abstains` | it answered a question the context can't support |
| `top_transfer_presented` | "help with transfers": the best computed transfer is missing |
| `top_sell_presented` | "who should I sell": the best computed outgoing player is missing |
| `no_invented_targets` | it recommends a player outside the squad and the computed options |
| `captain_correct` | transfer/captain questions: the computed captain isn't named |
| `has_sections` | "help with transfers": the advice format is missing a section |

Checks score the model's text only. In the app, the code-rendered plan table is shown above it;
the eval saves that table per run as `rendered_plan`. A snapshot's squad list is rebuilt from its
frozen database when loaded, so changes to its format are evaluated on old snapshots too.

Snapshots contain your squad and rank, and results contain answers about them, so both
folders are git-ignored.
