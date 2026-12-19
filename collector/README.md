# FPL data collector

A small Docker service that saves raw FPL API responses every gameweek, so the information
available at decision time can be replayed later (eval snapshots, training data, outcome
measurement) with whatever pipeline code exists then. Standard library Python, no GPU.

## What it captures

| Capture | When | What | If missed |
|---|---|---|---|
| `pre` | from 3 h before the deadline | `bootstrap-static` (prices, status, news), fixtures, every player's `element-summary`, and each tracked manager's entry, history, transfers and latest picks | Lost: recorded as `gwNN/pre.gap` |
| `post` | from 1 h after the deadline | each tracked manager's picks and transfers for the gameweek (the human baseline) | Caught up later |
| `results` | once the gameweek is `finished` and `data_checked` | `event/{gw}/live` (actual points) and that gameweek's fixtures | Caught up later |

Tracked managers are chosen once on first run and frozen in `managers.json`: the top 100 of
the overall league, plus 100 sampled below them (half log-spaced across rank bands, half
uniform over ranks), plus any IDs in `EXTRA_MANAGERS`.

Layout: `data/gwNN/<capture>/...json.gz`, a `gwNN/<capture>.done` marker (timings, request
count, errors) or `<capture>.gap`, plus `managers.json`, `heartbeat.json`, `collector.log`.
A `pre` capture is about 1,500 requests (~10 min) and a few MB compressed.

## How it stays running

* `restart: unless-stopped`: Docker restarts it after a crash or a reboot (Docker starts at boot).
* Every 15 min it checks what is due. Done markers stop repeats, and files already on disk are
  skipped, so an interrupted capture resumes instead of starting over.
* Rate-limited (5 requests/s at most), with retries and backoff on errors and on "the game is
  being updated". Generic user agent, no personal details.
* Health check: unhealthy if the last pass failed or is older than 90 min (`docker ps` shows it).

## Deploy

```bash
rsync -a --exclude data --exclude .env collector/ home:fpl-collector/
ssh home
cd fpl-collector
cp .env.example .env    # set START_GW, and EXTRA_MANAGERS to your own team ID if you like
docker compose up -d --build
```

## Operate

```bash
docker compose logs -f                      # what it is doing
docker compose ps                           # health
cat data/heartbeat.json                     # last pass, next deadline
ls data/gw*/                                # done / gap markers
docker compose exec collector python collector.py capture pre 17   # force a capture now
```

## Backup

`collector/install-backup.sh` installs a macOS LaunchAgent that runs `backup.sh` every
Wednesday at 12:00 (on wake if the Mac was asleep). It rsyncs `home:fpl-collector/data/` to
`~/fpl-collector-data` incrementally and never deletes locally. Log:
`~/Library/Logs/fpl-collector-backup.log`; last run: `~/fpl-collector-data/.last_backup`.
Run one now with `launchctl kickstart gui/$(id -u)/com.fpl-collector.backup`.

Run locally without Docker: `DATA_DIR=/tmp/fpl python collector/collector.py once`.
