#!/usr/bin/env python
"""
scart_start.py - ONE command that starts a SCART run properly. Cross-platform (Windows / Linux / macOS).

    python claude/scart_start.py --run-dir <run folder> [--stage all|module1|module2|...] [--force] [--no-browser]

What it does, in order:
  1. checks <run>/run_config.json exists and no run is already active in that folder;
  2. starts scart_runner.py as a DETACHED background process (survives the chat/terminal closing);
  3. starts scart_web.py, which keeps <run>/live.html up to date (exact SCART logo + live bars + log);
  4. opens live.html in the user's default browser;
  5. prints a small JSON summary and returns immediately.

Claude then reports progress with:   python claude/scart_runner.py --run-dir <run> --status
and can show the same data in a terminal with:   python claude/scart_watch.py --run-dir <run>
Use the python of the activated scart_env (sys.executable is reused for every child process).
"""
import argparse
import shlex
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
    except Exception:
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
    except Exception:
        return False


def scart_env_vars():
    """Make the child processes see the SAME conda env as this python: its Scripts/Library dirs on PATH
    (Rscript, DLLs) and R_HOME. Without this the runner may pick up another environment's R."""
    prefix = Path(sys.executable).resolve().parent
    if prefix.name == "bin":
        prefix = prefix.parent
    dirs = [prefix, prefix / "Library" / "bin", prefix / "Scripts", prefix / "bin", prefix / "Lib" / "R" / "bin", prefix / "lib" / "R" / "bin"]
    extra = {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
             "PATH": os.pathsep.join([str(d) for d in dirs if d.exists()] + [os.environ.get("PATH", "")])}
    for r in (prefix / "Lib" / "R", prefix / "lib" / "R"):
        if (r / "bin").exists():
            extra["R_HOME"] = str(r)
            break
    return extra


def spawn_detached(cmd, cwd, log_path):
    kw = {}
    if os.name == "nt":      # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        kw["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000
    else:
        kw["start_new_session"] = True
    log = open(log_path, "ab")
    env = dict(os.environ, **scart_env_vars())
    return subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, **kw)


def open_watch_window(py, run):
    """Open the live terminal view in its own window (Windows / macOS / Linux). One per run folder. Returns True if started."""
    mark = run / ".watch_window.pid"
    try:
        if mark.exists() and pid_alive(int(mark.read_text().strip())):
            return True                      # already open: the view follows the next stage by itself
    except (ValueError, OSError):
        pass
    cmd = [py, "-X", "utf8", str(HERE / "scart_watch.py"), "--run-dir", str(run)]
    try:
        if os.name == "nt":
            p = subprocess.Popen(cmd, creationflags=0x00000010, env=dict(os.environ, **scart_env_vars()))
        elif sys.platform == "darwin":
            line = " ".join(shlex.quote(c) for c in cmd)
            script = 'tell application "Terminal" to do script ' + json.dumps(line) + '\ntell application "Terminal" to activate'
            p = subprocess.Popen(["osascript", "-e", script])
        else:
            import shutil
            term = next((t for t in ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm") if shutil.which(t)), None)
            if not term:
                return False
            p = subprocess.Popen([term, "-e"] + cmd if term != "gnome-terminal" else [term, "--"] + cmd)
        mark.write_text(str(p.pid))
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-watch-window", action="store_true",
                    help="do not open the live terminal view in its own console window (Claude passes this and opens "
                         "the view in the app's Terminal panel instead)")
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    if not (run / "run_config.json").exists():
        sys.exit(f"[scart_start] {run} has no run_config.json - create it first (see claude/run_config.template.json).")

    pidfile = run / "pids.json"
    if pidfile.exists():
        try:
            old = json.loads(pidfile.read_text())
            if pid_alive(old.get("runner", -1)):
                sys.exit(f"[scart_start] A SCART run is already active in {run} (pid {old['runner']}). "
                         "Wait for it, or stop it first.")
        except ValueError:
            pass

    py = sys.executable
    (run / "logs").mkdir(exist_ok=True)
    t0 = time.time()
    cmd = [py, "-X", "utf8", str(HERE / "scart_runner.py"), "--run-dir", str(run), "--stage", a.stage]
    if a.force:
        cmd.append("--force")
    runner = spawn_detached(cmd, str(run), run / "runner_stdout.txt")

    # wait until the runner has written a fresh status.json, so the web writer never reads a stale "finished"
    status = run / "status.json"
    for _ in range(60):
        if status.exists() and status.stat().st_mtime > t0:
            break
        if runner.poll() is not None:
            sys.exit(f"[scart_start] runner exited immediately (code {runner.returncode}). See {run / 'runner_stdout.txt'}")
        time.sleep(0.5)

    web = spawn_detached([py, "-X", "utf8", str(HERE / "scart_web.py"), "--run-dir", str(run)], str(run), run / "web_stdout.txt")
    pidfile.write_text(json.dumps({"runner": runner.pid, "web": web.pid, "started": time.strftime("%Y-%m-%d %H:%M:%S")}))

    live = run / "live.html"
    for _ in range(40):
        if live.exists() and live.stat().st_mtime > t0:
            break
        time.sleep(0.25)
    opened = False
    if not a.no_browser and live.exists():
        try:
            opened = webbrowser.open(live.as_uri())
        except Exception:
            pass

    watch_opened = False
    if not a.no_watch_window:
        watch_opened = open_watch_window(py, run)
    print(json.dumps({
        "run_dir": str(run), "stage": a.stage, "runner_pid": runner.pid, "web_pid": web.pid,
        "live_page": str(live), "opened_in_browser": opened, "terminal_view_opened": watch_opened,
        "note": "" if watch_opened or a.no_watch_window else "Terminal view could not be opened automatically - give the user watch_command to paste in their own terminal.",
        "status_command": f'"{py}" "{HERE / "scart_runner.py"}" --run-dir "{run}" --status',
        "watch_command": f'"{py}" "{HERE / "scart_watch.py"}" --run-dir "{run}"',
    }, indent=2))


if __name__ == "__main__":
    main()
