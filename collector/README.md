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

Layout, one tree per season (a new season starts fresh, with new managers):
`data/2026-27/gwNN/<capture>/...json.gz` and a marker next to it:
`<capture>.done` (timings, requests, attempts, 404s), `<capture>.gap` (missed, or cut off at the
deadline with `partial_data`), or `<capture>.incomplete` (some requests failed; retried every
pass, only the missing files, for up to a day). Per season: `managers.json` and `start_gw` (the
first gameweek collected). At the top: `heartbeat.json`, `collector.log`.
A `pre` capture is about 1,500 requests (~10 min) and a few MB compressed.

## How it stays running

* `restart: unless-stopped`: Docker restarts it after a crash or a reboot (Docker starts at boot).
* Every 15 min it checks what is due. Done markers stop repeats, and files already on disk are
  skipped, so an interrupted or partly failed capture resumes instead of starting over. A
  capture is only marked done when every request succeeded (404s accepted).
* A `pre` capture stops fetching at the deadline, so it never holds post-deadline data.
* Rate-limited (5 requests/s at most), with retries and backoff on errors and on "the game is
  being updated". Generic user agent, no personal details.
* Health check: unhealthy if the last pass failed or is older than 90 min (`docker ps` shows it).

## Deploy

```bash
rsync -a --exclude data --exclude .env collector/ home:fpl-collector/
ssh home
cd fpl-collector
cp .env.example .env    # UID/GID from `id -u; id -g`; EXTRA_MANAGERS: your team ID if you like
mkdir -p data           # create it as you, or Docker creates it as root and the container can't write
docker compose up -d --build
```

## Operate

```bash
docker compose logs -f                      # what it is doing
docker compose ps                           # health
cat data/heartbeat.json                     # last pass, next deadline
ls data/*/gw*/                              # done / gap / incomplete markers
docker compose exec collector python collector.py capture pre 17   # force a capture now
```

## Backup

`collector/install-backup.sh` installs a macOS LaunchAgent that runs `backup.sh` every
Wednesday at 12:00 (on wake if the Mac was asleep). It rsyncs `home:fpl-collector/data/` to
`~/fpl-collector-data` incrementally and never deletes locally. Log:
`~/Library/Logs/fpl-collector-backup.log`; last run: `~/fpl-collector-data/.last_backup`.
Run one now with `launchctl kickstart gui/$(id -u)/com.fpl-collector.backup`.

Run locally without Docker: `DATA_DIR=/tmp/fpl python collector/collector.py once`.
