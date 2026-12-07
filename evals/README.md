# Evals

Compare models on identical, frozen inputs, scored automatically against the context
the model saw and the answers computed in code. No judge model is involved.

## Workflow

```bash
# 1. Fresh data (main.py option 2), then freeze it with your squad
python -m evals.snapshot --team-id <your FPL team id> --name gw15

# 2. Run each model you want to compare (one process per model keeps memory free)
python -m evals.run --snapshot evals/snapshots/gw15 --repeats 3
python -m evals.run --snapshot evals/snapshots/gw15 --repeats 3 --model mlx-community/Qwen3.5-9B-4bit

# 3. Side by side, plus what failed
python -m evals.report evals/results/gw15__*.json --failures
```

Use `--cases advice` to run a subset while iterating. Sampling is random (temperature
0.6), so use `--repeats 3` or more before trusting a difference between models.

## Cases

Generated from the snapshot's own data, so each has a known right answer:

| Kind | Example | Right answer comes from |
|---|---|---|
| advice | "Help me with transfers this week." | `fpl_optimizer` transfers and captain |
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
| `expected_facts` | the known right answer is missing |
| `abstains` | it answered a question the context can't support |
| `top_transfer_presented` | "help with transfers": the best computed transfer is missing |
| `top_sell_presented` | "who should I sell": the best computed outgoing player is missing |
| `no_invented_targets` | it recommends a player outside the squad and the computed options |
| `captain_correct` | transfer/captain questions: the computed captain isn't named |
| `has_sections` | "help with transfers": the advice format is missing a section |

Snapshots contain your squad and rank, and results contain answers about them, so both
folders are git-ignored.
