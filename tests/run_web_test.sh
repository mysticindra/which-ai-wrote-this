#!/bin/bash
# usage: tests/run_web_test.sh NAME [max_seconds]   (needs tests/web_server.py running on 8765; REPORTS and CHROME env vars)
NAME=$1; MAX=${2:-600}
rm -f "$REPORTS/$NAME.json"
"$CHROME" --headless=new --disable-gpu --no-sandbox --user-data-dir="$REPORTS/chrome_profile_$NAME" "http://127.0.0.1:8765/test/$NAME.html" >/dev/null 2>&1 &
PID=$!
for i in $(seq 1 $((MAX/2))); do [ -f "$REPORTS/$NAME.json" ] && break; sleep 2; done
kill $PID 2>/dev/null
cat "$REPORTS/$NAME.json" 2>/dev/null || echo "NO REPORT after ${MAX}s"
