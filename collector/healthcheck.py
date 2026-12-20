"""Docker health check: healthy if the last scheduling pass finished in the last 90 minutes and succeeded."""
import datetime as dt
import json
import os
import sys

try:
    beat = json.load(open(os.path.join(os.environ.get("DATA_DIR", "/data"), "heartbeat.json")))
    age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(beat["time"])
    sys.exit(0 if beat.get("ok") and age < dt.timedelta(minutes=90) else 1)
except Exception:
    sys.exit(1)
