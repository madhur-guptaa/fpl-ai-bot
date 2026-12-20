#!/bin/sh
# Copy the collector's data from the server to this machine. Incremental, and never deletes
# here what was removed on the server. Run daily by the LaunchAgent: it does nothing while the
# last backup is under FPL_BACKUP_EVERY_DAYS old (default 7), and retries a failed copy
# (e.g. the Mac just woke and the network is not up yet). FPL_BACKUP_FORCE=1 backs up now.
set -u
SRC="${FPL_BACKUP_SRC:-home:fpl-collector/data/}"
DEST="${FPL_BACKUP_DEST:-$HOME/fpl-collector-data}"
EVERY_DAYS="${FPL_BACKUP_EVERY_DAYS:-7}"
TRIES="${FPL_BACKUP_TRIES:-5}"
WAIT="${FPL_BACKUP_WAIT:-120}"
stamp() { date -u +%FT%TZ; }

mkdir -p "$DEST"
if [ "${FPL_BACKUP_FORCE:-0}" != 1 ] && [ -n "$(find "$DEST/.last_backup" -mtime "-$EVERY_DAYS" 2>/dev/null)" ]; then
  exit 0  # backed up recently
fi
i=1
while [ "$i" -le "$TRIES" ]; do
  echo "$(stamp) backup $SRC -> $DEST (try $i/$TRIES)"
  if rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" --exclude '*.tmp' "$SRC" "$DEST/"; then
    stamp > "$DEST/.last_backup"
    echo "$(stamp) done: $(du -sh "$DEST" | cut -f1)"
    exit 0
  fi
  [ "$i" -lt "$TRIES" ] && sleep "$WAIT"
  i=$((i + 1))
done
echo "$(stamp) FAILED after $TRIES tries; the next daily run tries again"
exit 1
