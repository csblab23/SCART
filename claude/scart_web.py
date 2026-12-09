#!/usr/bin/env python
"""
scart_web.py - keeps <run>/live.html up to date (read-only for the run) so it can be shown in a browser.

    python claude/scart_web.py --run-dir <run folder>

Shows the tool's full logo (SCART/external/logo1.png, untouched), overall + per-module progress and the
latest log lines. The page refreshes itself every 2 s; this script stops when the run finishes.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scart_runner as R          # noqa: E402  (re-uses the dashboard renderer)
from scart_watch import load_status, tail_lines   # noqa: E402  (share-safe readers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    last = None
    while True:
        st = load_status(run_dir)
        if st:
            focus = next((n for n, s in st["stages"].items() if s["state"] == "running"), None) or list(st["stages"])[-1]
            st["tail"] = tail_lines(run_dir, focus, 22)
            key = json.dumps(st, sort_keys=True)
            if key != last:
                R.write_dashboard(run_dir, st, out_name="live.html")
                last = key
            if st.get("finished"):
                return
        time.sleep(2)


if __name__ == "__main__":
    main()
