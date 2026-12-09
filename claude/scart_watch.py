#!/usr/bin/env python
"""
scart_watch.py - modern live progress screen for a SCART run (read-only).

    python claude/scart_watch.py --run-dir <run folder>

Shows an overall bar, one bar per module, elapsed / remaining-time hints, machine load and as many
log lines as fit in the terminal (colour-coded). It never writes to the run folder and opens
status.json with share-delete rights on Windows, so it cannot interfere with the running job.
Needs `rich` (installed with SCART). Ctrl+C closes it; it also exits by itself when the run finishes.
"""
import argparse
import json
import os
import re
import sys
import time

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

STAGES = {
    "module1": ("1", "Get & QC data", "download / load data, tumour-vs-normal, QC"),
    "module2": ("2", "Annotate cell types", "PopV consensus annotation"),
    "module3": ("3", "Find malignant cells", "scMalignantFinder + SCEVAN, surfaceome DEG, Cancer Composition"),
    "module4a": ("4a", "Single CAR-T target", "efficacy vs safety against healthy atlases"),
    "module4b": ("4b", "Dual CAR-T target", "genetic algorithm over AND / OR / AND-NOT gene pairs"),
}
ACCENT, OK, RUN, BAD, DIM = "#2dd4bf", "#4ade80", "#60a5fa", "#f87171", "grey58"
ICONS = {"module1": "📥", "module2": "🔬", "module3": "🧬", "module4a": "🎯", "module4b": "⚡"}
SHORT = {"module1": "Data", "module2": "Cells", "module3": "Tumour", "module4a": "Single", "module4b": "Dual"}
GRAD = ["#2dd4bf", "#38bdf8", "#60a5fa", "#818cf8", "#a78bfa"]



_G = {"S": ["▄▀▀▀▄", "█▄▄▄ ", " ▀▀▀█", "▀▄▄▄▀"], "C": ["▄▀▀▀▄", "█    ", "█    ", "▀▄▄▄▀"],
      "A": ["▄▀▀▀▄", "█▀▀▀█", "█   █", "█   █"], "R": ["█▀▀▀▄", "█▄▄▄▀", "█  █ ", "█   █"],
      "T": ["▀▀█▀▀", "  █  ", "  █  ", "  █  "]}


def big_title():
    rows = []
    for r in range(4):
        t = Text()
        for i, ch in enumerate("SCART"):
            t.append(_G[ch][r] + "  ", style=("bold #ef4444" if ch in "CAR" else "bold"))
        rows.append(t)
    return Group(*rows)


def gradient(text, bold=True):
    t = Text()
    for i, ch in enumerate(text):
        t.append(ch, style=("bold " if bold else "") + GRAD[min(len(GRAD) - 1, i * len(GRAD) // max(len(text), 1))])
    return t


_LOGO_CACHE = {}


def stepper(stages, spin):
    """● ━━ ● ━━ ○  pipeline strip: one node per module, coloured by state."""
    t = Text()
    items = list(stages.items())
    for k, (name, s) in enumerate(items):
        st = s["state"]
        col = {"done": OK, "skipped": DIM, "running": RUN, "failed": BAD}.get(st, "grey37")
        dot = {"done": "●", "skipped": "◌", "running": spin, "failed": "✘"}.get(st, "○")
        t.append(f"{ICONS[name]} ", style="")
        t.append(f"{dot} ", style="bold " + col)
        t.append(SHORT[name], style=("bold " if st == "running" else "") + (col if st != "pending" else "grey50"))
        if k < len(items) - 1:
            t.append("  ━━━  ", style=OK if st in ("done", "skipped") else "grey30")
    return t


def read_shared(path, max_bytes=None):
    """Read a file without blocking the writer (Windows: FILE_SHARE_READ|WRITE|DELETE)."""
    if os.name != "nt":
        with open(path, "rb") as f:
            if max_bytes:
                f.seek(0, 2); f.seek(max(0, f.tell() - max_bytes))
            return f.read()
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.CreateFileW.restype = wintypes.HANDLE
    h = k.CreateFileW(path, 0x80000000, 7, None, 3, 0x80, None)
    if h in (None, wintypes.HANDLE(-1).value, 0xFFFFFFFFFFFFFFFF):
        raise OSError("cannot open " + path)
    try:
        size = wintypes.LARGE_INTEGER()
        k.GetFileSizeEx(h, ctypes.byref(size))
        n = size.value
        start = max(0, n - max_bytes) if max_bytes else 0
        k.SetFilePointerEx(h, ctypes.c_longlong(start), None, 0)
        buf = ctypes.create_string_buffer(int(n - start))
        got = wintypes.DWORD()
        k.ReadFile(h, buf, int(n - start), ctypes.byref(got), None)
        return buf.raw[:got.value]
    finally:
        k.CloseHandle(h)


def fmt_t(sec):
    sec = int(max(0, sec))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def load_status(run_dir):
    try:
        return json.loads(read_shared(os.path.join(run_dir, "status.json")).decode("utf-8"))
    except (OSError, ValueError):
        return None


def tail_lines(run_dir, stage, want):
    p = os.path.join(run_dir, "logs", f"{stage}.log")
    try:
        raw = read_shared(p, 60000).decode("utf-8", "replace")
    except OSError:
        return []
    out = []
    for chunk in raw.replace("\r", "\n").split("\n"):
        c = chunk.rstrip()
        if not c.strip() or re.match(r"^\s*\d+%\|", c) or "warnings.warn" in c or "SparseEfficiencyWarning" in c:
            continue
        if out and out[-1] == c:
            continue
        out.append(c)
    return out[-want:]


def style_line(line, width):
    t = Text(line[:width - 6], no_wrap=True, overflow="ellipsis")
    low = line.lower()
    if "error" in low or "traceback" in low or "failed" in low:
        t.stylize(BAD)
    elif "warning" in low or "warn" in low:
        t.stylize("#fbbf24")
    elif line.lstrip().startswith(("✓", "✅")) or " done" in low or "saved" in low or "completed" in low:
        t.stylize(OK)
    elif re.match(r"^\s*=+", line) or low.lstrip().startswith("step"):
        t.stylize("bold " + ACCENT)
    else:
        t.stylize(DIM)
    return t


def machine_line():
    try:
        import psutil
        vm = psutil.virtual_memory()
        total = psutil.cpu_count() or 1
        busy = psutil.cpu_percent() / 100 * total   # whole-machine load expressed as a number of CPUs
        return f"CPU {busy:4.1f}/{total} in use   RAM {vm.used / 2**30:5.1f}/{vm.total / 2**30:.0f} GB"
    except Exception:
        return ""


def load_side_task(run_dir):
    """<run>/side_task.json = {"title","log","pid","started"}: a diagnostic/install task that should appear in this window."""
    try:
        return json.loads(read_shared(os.path.join(run_dir, "side_task.json")).decode("utf-8-sig"))
    except (OSError, ValueError):
        return None


def side_task_state(side):
    try:
        data = read_shared(side["log"], 60000)
        utf16 = bytes([0]) in data[:400]       # Windows PowerShell 5.1 writes redirected output as UTF-16
        raw = data.decode("utf-16-le" if utf16 else "utf-8", "replace").lstrip(chr(0xFEFF))
    except (OSError, KeyError):
        raw = ""
    lines = [c.rstrip() for c in raw.splitlines() if c.strip()]
    steps = [int(m.group(1)) for l in lines for m in [re.search(r'"?(\d{1,2})\) ', l)] if m]
    exited = [l for l in lines if "EXIT CODE" in l]
    alive = not exited
    if alive and side.get("pid"):
        try:
            import psutil
            alive = psutil.pid_exists(int(side["pid"]))
        except Exception:
            pass
    frac = 0.0 if alive and not steps else (min(0.97, max(steps) / 11) if alive and steps else (1.0 if exited and exited[-1].strip().endswith("0") else 0.5))
    return alive, frac, lines


def results_panel(run_dir, rows):
    """Final Single / Dual CAR-T target tables (top `rows` each) for the end of a run."""
    try:
        import scart_results as SR
        res = SR.load_results(run_dir, top=rows)
    except Exception:
        return None
    if not (res["single"] or res["dual"]):
        return None
    out = []
    for title, key, dual in ((SR.SINGLE_TITLE, "single", False), (SR.DUAL_TITLE, "dual", True)):
        if not res[key]:
            continue
        t = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, header_style=DIM, title=title, title_style="bold " + OK, title_justify="left")
        for c in ("#", "Gene pair" if dual else "Gene", "Efficacy", "Avg safety", "Safety HPA", "Safety Tabula"):
            t.add_column(c, no_wrap=True)
        for r in res[key]:
            t.add_row(r["rank"], Text(r["target"], style="bold"), r["efficacy"], Text(r["avg_safety"], style="bold"), r["safety"], r["safety2"])
        out.append(t)
    return Panel(Group(*out), title="results", title_align="left", border_style=OK, padding=(0, 1))


def build(run_dir, console, spin):
    st = load_status(run_dir)
    if not st:
        return Panel(Text("Waiting for the run to start…", style=DIM), title="SCART", border_style=ACCENT), False
    stages = st["stages"]
    done = sum(1 for s in stages.values() if s["state"] in ("done", "skipped"))
    run_prog = sum(s["progress"] for s in stages.values() if s["state"] == "running")
    overall = (done + run_prog) / max(len(stages), 1)
    failed = any(s["state"] == "failed" for s in stages.values())
    elapsed = st.get("elapsed", 0)
    finished = st.get("finished", False)

    side0 = load_side_task(run_dir)
    diagnosing = bool(side0) and side_task_state(side0)[0]
    if failed and diagnosing:      # the module failed, but a diagnostic is working on it right now
        badge = Text("  ✘ MODULE FAILED · " + spin + " DIAGNOSING  " + fmt_t(time.time() - side0.get("started", time.time())) + " ",
                     style="bold black on #fbbf24")
    else:
        badge = Text(("  ✔ FINISHED  " if finished and not failed else "  ✘ FAILED  " if failed else f"  {spin} RUNNING  ") + fmt_t(elapsed) + " ",
                     style=("bold black on " + (OK if finished and not failed else BAD if failed else RUN)))
    head = Table.grid(expand=True)
    head.add_column(ratio=1); head.add_column(justify="right")
    right = Group(badge, Text(""), Text(st["run_name"], style="bold", justify="right"),
                  Text(st["cancer_type"], style=DIM, justify="right"),
                  Text("Single-Cell Automated CAR-T target discovery", style=DIM, justify="right"),
                  Text("CSIR-IGIB", style=DIM, justify="right"))
    head.add_row(big_title(), right)
    flow = stepper(stages, spin)
    bar = ProgressBar(total=100, completed=overall * 100, width=max(20, console.width - 22),
                      complete_style=BAD if failed else OK if finished else ACCENT, finished_style=OK)
    obar = Table.grid(expand=True); obar.add_column(); obar.add_column(justify="right", width=6)
    obar.add_row(bar, Text(f"{overall * 100:.0f}%", style="bold"))

    tbl = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, header_style=DIM)
    for c, w in (("", 2), ("Module", 34), ("Progress", None), ("%", 5), ("Time", 8)):
        tbl.add_column(c, width=w, no_wrap=True, justify="right" if c in ("%", "Time") else "left")
    running = None
    for name, s in stages.items():
        num, title, sub = STAGES[name]
        state = s["state"]
        pct = 100 if state in ("done", "skipped") else s["progress"] * 100
        icon, col = {"done": ("✔", OK), "skipped": ("↷", DIM), "running": (spin, RUN), "failed": ("✘", BAD)}.get(state, ("·", DIM))
        if state == "running":
            running = name
        pb = ProgressBar(total=100, completed=pct, width=max(12, console.width - 70),
                         complete_style={"done": OK, "running": RUN, "failed": BAD}.get(state, DIM), style="grey23")
        tbl.add_row(Text(icon, style=col), Text.assemble((f"{ICONS[name]}  ", ""), (title, "bold" if state == "running" else "")),
                    pb, f"{pct:.0f}", fmt_t(s["elapsed"]) if state != "pending" else "–")

    focus = running or next((n for n, s in stages.items() if s["state"] == "failed"), None) or list(stages)[-1]
    side = load_side_task(run_dir)          # optional diagnostic / install task shown INSIDE this window
    used = 4 + 6 + len(stages) + 6 + (2 if side else 0)
    want = max(8, console.height - used - 2)
    log_title = f"live log · {STAGES[focus][1]}"
    if side:
        s_alive, s_frac, s_lines = side_task_state(side)
        s_col = RUN if s_alive else (OK if s_frac >= 1 else BAD)
        tbl.add_row(Text(spin if s_alive else ("✔" if s_frac >= 1 else "✘"), style=s_col),
                    Text.assemble(("🧪  ", ""), ("side task: " + side.get("title", "task"), "bold" if s_alive else "")),
                    ProgressBar(total=100, completed=s_frac * 100, width=max(12, console.width - 70),
                                complete_style=s_col, style="grey23"),
                    f"{s_frac * 100:.0f}", fmt_t(time.time() - side.get("started", time.time())) if s_alive else "–")
        lines = s_lines[-want:]
        log_title = "live log · side task · " + side.get("title", "task")
        finished = finished and not s_alive
    else:
        lines = tail_lines(run_dir, focus, want)
    log = Group(*[style_line(l, console.width) for l in lines]) if lines else Text("(no output yet)", style=DIM)
    foot = machine_line()
    parts = [head, Text(""), flow, Text(""), obar, tbl, Panel(log, title=log_title, title_align="left", border_style=DIM, padding=(0, 1))]
    if finished and not failed:                  # run is over: show the final results instead of the log
        res_panel = results_panel(run_dir, max(3, (console.height - used - 8) // 2))
        if res_panel is not None:
            parts[-1] = res_panel
    if st.get("error"):
        parts.append(Text(st["error"][:400], style=BAD))
    parts.append(Text((foot + "   " if foot else "") + "Ctrl+C closes this view — the run keeps going", style=DIM))
    return Panel(Group(*parts), border_style=BAD if failed else OK if finished else ACCENT, box=box.ROUNDED), finished


def build_task(log, title, pid, t0, console, spin):
    """Same SCART screen for a single task that is not a pipeline stage (diagnostics, installs, compiles):
    the task writes a log file; this view shows the title, a RUNNING/FINISHED badge, a bar and the live log."""
    try:
        data = read_shared(log, 60000)
        nul = bytes([0])
        utf16 = nul in data[:400]      # Windows PowerShell 5.1 writes redirected output as UTF-16
        raw = data.decode("utf-16-le" if utf16 else "utf-8", "replace").lstrip(chr(0xFEFF))
    except OSError:
        raw = ""
    lines = [c.rstrip() for c in raw.splitlines() if c.strip()]
    steps = [int(m.group(1)) for l in lines for m in [re.search(r'"?(\d{1,2})\) ', l)] if m]
    alive = True
    try:
        import psutil
        alive = psutil.pid_exists(pid) if pid else True
    except Exception:
        pass
    done = any("EXIT CODE" in l for l in lines) or not alive
    failed = done and any("EXIT CODE" in l and "EXIT CODE 0" not in l for l in lines)
    frac = 1.0 if done and not failed else min(0.97, (max(steps) if steps else 0) / 11)
    elapsed = time.time() - t0
    badge = Text(("  ✔ FINISHED  " if done and not failed else "  ✘ FAILED  " if failed else f"  {spin} RUNNING  ") + fmt_t(elapsed) + " ",
                 style="bold black on " + (OK if done and not failed else BAD if failed else RUN))
    head = Table.grid(expand=True); head.add_column(ratio=1); head.add_column(justify="right")
    head.add_row(big_title(), Group(badge, Text(""), Text(title, style="bold", justify="right"),
                                    Text("diagnostic task", style=DIM, justify="right"),
                                    Text("Single-Cell Automated CAR-T target discovery", style=DIM, justify="right")))
    bar = ProgressBar(total=100, completed=frac * 100, width=max(20, console.width - 22),
                      complete_style=BAD if failed else OK if done else ACCENT, finished_style=OK)
    obar = Table.grid(expand=True); obar.add_column(); obar.add_column(justify="right", width=6)
    obar.add_row(bar, Text(f"{frac * 100:.0f}%", style="bold"))
    want = max(8, console.height - 16)
    body = Group(*[style_line(l, console.width) for l in lines[-want:]]) if lines else Text("(no output yet)", style=DIM)
    foot = machine_line()
    parts = [head, Text(""), obar, Panel(body, title="live log", title_align="left", border_style=DIM, padding=(0, 1)),
             Text((foot + "   " if foot else "") + "Ctrl+C closes this view - the task keeps going", style=DIM)]
    return Panel(Group(*parts), border_style=BAD if failed else OK if done else ACCENT, box=box.ROUNDED), done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir")
    ap.add_argument("--log", help="watch a single task's log file instead of a run folder")
    ap.add_argument("--title", default="SCART task")
    ap.add_argument("--pid", type=int, default=0, help="process to follow (view ends when it exits)")
    a = ap.parse_args()
    if not a.run_dir and not a.log:
        ap.error("give --run-dir <run folder> or --log <task log file>")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    console = Console()
    t_start = time.time()
    frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    i = 0
    with Live(console=console, refresh_per_second=4, screen=True) as live:
        while True:
            if a.log:
                panel, finished = build_task(os.path.abspath(a.log), a.title, a.pid, t_start, console, frames[i % len(frames)])
            else:
                panel, finished = build(os.path.abspath(a.run_dir), console, frames[i % len(frames)])
            live.update(panel)
            i += 1
            if finished and a.log:     # run view stays open: the next stage/retry shows up in the same window
                time.sleep(1.5)
                break
            time.sleep(0.5)
    console.print(panel)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
