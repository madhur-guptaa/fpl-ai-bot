#!/bin/sh
# Copy the collector's data from the server to this machine. Incremental, and never deletes
# here what was removed on the server. Override the source/destination with env vars.
set -eu
SRC="${FPL_BACKUP_SRC:-home:fpl-collector/data/}"
DEST="${FPL_BACKUP_DEST:-$HOME/fpl-collector-data}"
mkdir -p "$DEST"
echo "$(date -u +%FT%TZ) backup $SRC -> $DEST"
rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" --exclude '*.tmp' "$SRC" "$DEST/"
date -u +%FT%TZ > "$DEST/.last_backup"
echo "$(date -u +%FT%TZ) done: $(du -sh "$DEST" | cut -f1)"
