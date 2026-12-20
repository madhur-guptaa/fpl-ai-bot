#!/bin/sh
# Install a macOS LaunchAgent that runs backup.sh daily at 12:00 local time (on wake if the Mac
# was asleep) and at login. backup.sh itself only copies when the last backup is a week old. Re-run to update; uninstall with:
#   launchctl bootout gui/$(id -u)/com.fpl-collector.backup && rm ~/Library/LaunchAgents/com.fpl-collector.backup.plist
set -eu
LABEL=com.fpl-collector.backup
SCRIPT="$(cd "$(dirname "$0")" && pwd)/backup.sh"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/fpl-collector-backup.log"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/sh</string><string>$SCRIPT</string></array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>12</integer><key>Minute</key><integer>0</integer></dict>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
PLIST
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $PLIST (log: $LOG)"
