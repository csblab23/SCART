#!/usr/bin/env python
"""
scart_runner.py - run SCART modules in an isolated run folder with live progress.

Used by Claude (see ../CLAUDE.md) so a wet-lab user never has to write Python.
It does NOT change SCART's science: it only calls the public SCART functions
with the parameters in <run-dir>/run_config.json and reports progress.

    python claude/scart_runner.py --run-dir <dir> --stage all        # run everything configured
    python claude/scart_runner.py --run-dir <dir> --stage module3    # one stage
    python claude/scart_runner.py --run-dir <dir> --status           # pretty status block
    python claude/scart_runner.py --run-dir <dir> --stage all --force  # ignore finished stages

Writes into <run-dir>:
    status.json       machine-readable progress (Claude polls this)
    dashboard.html    auto-refreshing visual dashboard (open in a browser)
    logs/<stage>.log  full output of every stage

Run it with the python of the activated scart_env conda environment.
"""
import argparse
import glob
import html
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WARN_RX = re.compile(r"SCEVAN failed|SCEVAN Rscript exited|Falling back to scMalignantFinder|SCEVAN was not run")
STAGES = ["module1", "module2", "module3", "module4a", "module4b"]
TITLES = {
    "module1":  ("1", "Get & QC data",             "Download / load data, tumour-vs-normal sorting, QC"),
    "module2":  ("2", "Annotate cell types",       "PopV consensus annotation against Tabula Sapiens"),
    "module3":  ("3", "Find malignant cells",      "scMalignantFinder + SCEVAN, surfaceome DEG, Cancer Composition Score"),
    "module4a": ("4a", "Single CAR-T target",      "Efficacy vs safety, ranked against healthy atlas(es)"),
    "module4b": ("4b", "Dual CAR-T target", "Genetic algorithm over AND / OR / AND-NOT gene pairs"),
}

# Log lines that tell us how far a stage is. (regex, fraction-complete after seeing it)
MARKERS = {
    "module1": [(r"Reading|Downloading|GEO", .15), (r"SAMPLE SUMMARY", .45), (r"QC Filtering", .75),
                (r"h5ad created", 1.0)],
    "module2": [(r"[Rr]eference:", .05), (r"Running Process_Query", .12), (r"Process_Query done", .25),
                (r"final_popv_annotated", .97)],  # each "<method> completed" line adds progress, see pump()
    "module3": [(r"Step 2\b|STEP 2", .05), (r"Step 3\b|STEP 3", .08), (r"Step 4a", .15), (r"Step 4b", .45),
                (r"Step 4c", .62), (r"Step 5\b", .66), (r"Step 6", .70), (r"Step 7", .72),
                (r"Step 8\b|Step 8:", .76), (r"Step 8b|Cancer Composition", .88), (r"Step 9", .96)],
    "module4a": [(r"Loading tumour", .05), (r"ATLAS 1/2|Atlas selection", .15), (r"ATLAS 2/2", .45),
                 (r"[Tt]issue", .65), (r"Robust Rank|RRA", .85)],
    "module4b": [(r"ATLAS 1/2", .05), (r"Running island-model GA", .08), (r"ATLAS 2/2", .50),
                 (r"[Tt]issue", .85), (r"Robust Rank|RRA", .93)],
}

DONE_FILES = {
    "module1":  lambda d, c: glob.glob(os.path.join(d, "*_tumor.h5ad")) or glob.glob(os.path.join(d, "GSE_data", "*_tumor.h5ad")),
    "module2":  lambda d, c: glob.glob(os.path.join(d, "popv_results", "final_popv_annotated.h5ad")),
    "module3":  lambda d, c: glob.glob(os.path.join(d, "preprocessing_results", "final_tumor.h5ad")),
    "module4a": lambda d, c: glob.glob(os.path.join(d, "final_single_gene_candidates_RRA_HPA_Tabula.csv" if c["atlas"]["mode"] == "both" else f"single_gene_results_{c['atlas']['mode']}.csv")),
    "module4b": lambda d, c: glob.glob(os.path.join(d, "final_candidates_RRA_HPA_Tabula.csv" if c["atlas"]["mode"] == "both" else f"two_gene_hof_{c['atlas']['mode']}.csv")),
}

DEFAULTS = {
    "min_genes": 200, "max_mt": 40, "batch_key": None, "exclude_gsm_ids": [],
    "manual_annotation_col": None, "target_cell_labels": None,
    "popv": {"nsamples": 300, "seed": 0, "n_jobs": 1},
    "module3": {"malignant_strategy": "intersection", "log2fc_threshold": 2.0, "pval_adj_threshold": 0.05,
                "cc_score_threshold": 0.5, "scevan_ref_max_cells": 100, "scevan_par_cores": 1,
                "scevan_batch_size": 3000, "scevan_organism": "human", "scevan_subclones": False,
                "min_malignant_per_sample": 100, "run_cancer_composition": True},
    "atlas": {"mode": "both", "hpa_path": None, "tabula_path": None, "safety_threshold": 0.9,
              "rra_efficacy_threshold": 0.7, "rra_safety_threshold": 0.9},
    "module4b": {"pop_size": 1000, "Gmax": 100, "patience": 50, "n_runs": 10, "n_jobs": None},
}


# ----------------------------------------------------------------------------- config
def load_config(run_dir):
    p = os.path.join(run_dir, "run_config.json")
    if not os.path.exists(p):
        sys.exit(f"[scart_runner] No run_config.json in {run_dir}. Claude must create it first.")
    with open(p, encoding="utf-8") as f:
        user = json.load(f)
    cfg = json.loads(json.dumps(DEFAULTS))
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    for need in ("cancer_type", "inputs", "stages"):
        if need not in cfg:
            sys.exit(f"[scart_runner] run_config.json is missing '{need}'.")
    if cfg["manual_annotation_col"] and "module2" in cfg["stages"]:
        cfg["stages"] = [s for s in cfg["stages"] if s != "module2"]  # PopV is skipped by SCART itself
    cfg["stages"] = [s for s in STAGES if s in cfg["stages"]]
    return cfg


# ----------------------------------------------------------------------------- stage code
def stage_code(stage, cfg):
    """Python source executed inside the run folder. Only passes values the user/config set."""
    c = json.dumps(cfg)
    # Always import the SCART that sits in THIS repo (a stale copy may be installed in site-packages),
    # and make every file path SCART builds forward-slashed: SCART writes them into R scripts, where a
    # Windows backslash path such as C:\scart\x is a syntax error ("'\s' is an unrecognized escape").
    head = (f"import json, sys, os, types\nsys.path.insert(0, {REPO_ROOT!r})\nHERE_CLAUDE = {os.path.dirname(os.path.abspath(__file__))!r}\nC = json.loads({c!r})\n"
            + textwrap.dedent("""
            def _forward_slash_paths(module):
                if os.name != "nt":
                    return
                bs = chr(92)
                p = types.SimpleNamespace(**{k: getattr(os.path, k) for k in dir(os.path) if not k.startswith("__")})
                p.join = lambda *a: os.path.join(*a).replace(bs, "/")
                o = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
                o.path = p
                module.os = o
        """))
    if stage == "module1":
        return head + textwrap.dedent("""
            import SCART
            from SCART.geo_fetcher import SampleAnnotator
            kw = dict(cancer_type=C["cancer_type"], min_genes=C["min_genes"], max_mt=C["max_mt"])
            for k in ("manual_annotation_col", "batch_key", "target_cell_labels"):
                if C.get(k): kw[k] = C[k]
            if C.get("exclude_gsm_ids"): kw["exclude_gsm_ids"] = C["exclude_gsm_ids"]
            ann = SampleAnnotator(*C["inputs"], **kw)
            normal, tumor, unspecified, info, query_h5ad, ct, results = ann.run()
            print("Tumour samples:", tumor); print("Output file:", query_h5ad)
        """)
    if stage == "module2":
        return head + textwrap.dedent("""
            from SCART import popv_annotation
            p = C["popv"]; kw = dict(nsamples=p["nsamples"], seed=p["seed"], n_jobs=p["n_jobs"],
                                     user_reference=C["tabula_reference"])
            if C.get("batch_key"): kw["batch_key"] = C["batch_key"]
            adata = popv_annotation.auto_run_popv(**kw)
            print(adata.obs["popv_majority_vote_prediction"].value_counts())
        """)
    if stage == "module3":
        return head + textwrap.dedent("""
            from SCART import preprocessing
            _forward_slash_paths(preprocessing)
            sys.path.insert(0, HERE_CLAUDE)
            import scart_winr; scart_winr.install(preprocessing)   # start SCEVAN's R the way that does not crash on Windows
            m = dict(C["module3"])
            kw = dict(adata=None, reference_h5ad=C["tabula_reference"], scevan_sample_name="SCEVAN_run", **m)
            if C.get("target_cell_labels"): kw["target_cell_labels"] = C["target_cell_labels"]
            a = preprocessing.run_preprocessing_pipeline(**kw)
            print(a.uns["final_gene_selection"])
        """)
    if stage == "module4a":
        return head + textwrap.dedent("""
            from SCART.gene_combination_predictor import one_gene_combination as g
            _forward_slash_paths(g)   # Windows: R scripts need forward-slash paths
            A = C["atlas"]
            kw = dict(atlas=A["mode"], safety_threshold=A["safety_threshold"],
                      rra_efficacy_threshold=A["rra_efficacy_threshold"], rra_safety_threshold=A["rra_safety_threshold"])
            if A.get("hpa_path"): kw["hpa_path"] = A["hpa_path"]
            if A.get("tabula_path"): kw["tabula_path"] = A["tabula_path"]
            r = g.run(**kw)
            print("module4a finished")
        """)
    if stage == "module4b":
        return head + textwrap.dedent("""
            if __name__ == '__main__':   # required on Windows: worker processes re-import this script
                from SCART.gene_combination_predictor import two_gene_combination as g
                _forward_slash_paths(g)   # Windows: R scripts need forward-slash paths
                sys.path.insert(0, HERE_CLAUDE); import scart_winmp; scart_winmp.install(g)   # Windows: GA workers need spawn-safe setup
                A = C["atlas"]; B = C["module4b"]
                kw = dict(atlas=A["mode"], safety_threshold=A["safety_threshold"],
                          rra_efficacy_threshold=A["rra_efficacy_threshold"], rra_safety_threshold=A["rra_safety_threshold"],
                          pop_size=B["pop_size"], Gmax=B["Gmax"], patience=B["patience"], n_runs=B["n_runs"])
                if B.get("n_jobs"): kw["n_jobs"] = B["n_jobs"]
                if A.get("hpa_path"): kw["hpa_path"] = A["hpa_path"]
                if A.get("tabula_path"): kw["tabula_path"] = A["tabula_path"]
                r = g.run(**kw)
                print("module4b finished")
        """)
    raise ValueError(stage)


# ----------------------------------------------------------------------------- status + rendering
def fmt_t(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def bar(frac, width=28):
    n = int(round(max(0, min(1, frac)) * width))
    return "█" * n + "░" * (width - n)


def icon(state):
    return {"done": "✔", "running": "▶", "pending": "·", "failed": "✘", "skipped": "↷"}.get(state, "?")


def status_block(st):
    """Plain-text card Claude can paste into chat verbatim."""
    done = sum(1 for s in st["stages"].values() if s["state"] in ("done", "skipped"))
    total = len(st["stages"])
    overall = (done + sum(s["progress"] for s in st["stages"].values() if s["state"] == "running")) / max(total, 1)
    L = [f"╭─ SCART · {st['run_name']} · {st['cancer_type']} " + "─" * 6,
         f"│ Overall  {bar(overall)} {overall * 100:4.0f}%   elapsed {fmt_t(st['elapsed'])}"]
    for name, s in st["stages"].items():
        num, title, _ = TITLES[name]
        extra = f"{s['progress'] * 100:3.0f}%  {fmt_t(s['elapsed'])}" if s["state"] == "running" else (fmt_t(s['elapsed']) if s["state"] == "done" else "")
        L.append(f"│ {icon(s['state'])} {num:>2}  {title:<27}{bar(s['progress'] if s['state'] != 'done' else 1, 16)}  {s['state']:<8} {extra}")
    if st.get("last_line"):
        L.append("│ ↳ " + st["last_line"][:90])
    for w in st.get("warnings", [])[-2:]:
        L.append("│ ⚠ " + w[:90])
    if st.get("error"):
        L.append("│ ✘ " + st["error"][:200])
    L.append("╰" + "─" * 60)
    return "\n".join(L)


def _logo_data_uri():
    import base64
    # the tool's own full logo (SCART/external/logo1.png); fall back to the small copy only if it is missing
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "..", "SCART", "external", "logo1.png")
    if not os.path.exists(p):
        p = os.path.join(here, "assets", "scart_logo.png")
    try:
        with open(p, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    except OSError:
        return ""



def _results_html(run_dir):
    """Final Single / Dual CAR-T target tables for the live page (top 10 each, only what exists so far)."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import scart_results as SR
        res = SR.load_results(run_dir)
    except Exception:
        return ""
    def table(title, rows, dual):
        if not rows:
            return ""
        h = "".join(f"<tr><td>{html.escape(str(r['rank']))}</td><td class='g'>{html.escape(r['target'])}</td>"
                    + f"<td>{r['efficacy']}</td><td><b>{r['avg_safety']}</b></td><td>{r['safety']}</td><td>{r['safety2']}</td></tr>" for r in rows)
        return (f"<div class='res'><h2>{html.escape(title)}</h2><table><tr><th>#</th><th>{'Gene pair' if dual else 'Gene'}</th>"
                + f"<th>Efficacy</th><th>Avg safety</th><th>Safety (HPA)</th><th>Safety (Tabula)</th></tr>{h}</table></div>")
    body = table(SR.SINGLE_TITLE, res["single"], False) + table(SR.DUAL_TITLE, res["dual"], True)
    return ("<h2 class='rh'>Results</h2>" + body) if body else ""


def write_dashboard(run_dir, st, out_name="dashboard.html"):
    cards = []
    for name, s in st["stages"].items():
        num, title, sub = TITLES[name]
        pct = 100 if s["state"] == "done" else int(s["progress"] * 100)
        cards.append(f"""<div class="card {s['state']}"><div class="n">{html.escape(num)}</div>
<div class="b"><div class="t">{html.escape(title)}<span class="pill">{s['state']}</span></div>
<div class="s">{html.escape(sub)}</div>
<div class="track"><div class="fill" style="width:{pct}%"></div></div>
<div class="m">{pct}% · {fmt_t(s['elapsed'])}</div></div></div>""")
    done = sum(1 for s in st["stages"].values() if s["state"] in ("done", "skipped"))
    overall = (done + sum(s["progress"] for s in st["stages"].values() if s["state"] == "running")) / max(len(st["stages"]), 1)
    refresh = '<meta http-equiv="refresh" content="2">'  # always every 2 s (also after the run ends, so the next stage shows up)
    page = f"""<!doctype html><html><head><meta charset="utf-8">{refresh}<title>SCART · {html.escape(st['run_name'])}</title>
<style>
:root{{--bg:#0f1720;--fg:#e6edf3;--mut:#8b98a5;--card:#16212c;--line:#243445;--acc:#2dd4bf;--run:#60a5fa;--bad:#f87171}}
@media(prefers-color-scheme:light){{:root{{--bg:#f6f8fa;--fg:#1f2933;--mut:#5b6b7a;--card:#fff;--line:#d8e0e8;--acc:#0d9488;--run:#2563eb;--bad:#dc2626}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,Segoe UI,sans-serif}}
.w{{max-width:820px;margin:0 auto;padding:32px 20px}}h1{{margin:0;font-size:24px}}.sub{{color:var(--mut);margin:4px 0 22px}}
.top{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:18px}}
.track{{height:10px;background:var(--line);border-radius:99px;overflow:hidden}}.fill{{height:100%;background:var(--acc);border-radius:99px;transition:width .6s}}
.card{{display:flex;gap:16px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:12px}}
.card.running{{border-color:var(--run)}}.card.running .fill{{background:var(--run)}}.card.failed{{border-color:var(--bad)}}.card.failed .fill{{background:var(--bad)}}
.card.pending{{opacity:.55}}.n{{width:40px;height:40px;border-radius:50%;background:var(--line);display:grid;place-items:center;font-weight:700;flex:none}}
.b{{flex:1}}.t{{font-weight:600;display:flex;justify-content:space-between}}.s,.m{{color:var(--mut);font-size:13px;margin:2px 0 8px}}.m{{margin:6px 0 0}}
.pill{{font-size:12px;font-weight:500;color:var(--mut)}}pre{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;overflow:auto;font-size:12px;color:var(--mut)}}

.rh{{margin:26px 0 10px;font-size:20px}}.res{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 18px;margin-bottom:14px}}
.res h2{{margin:0 0 8px;font-size:17px;color:var(--acc)}}.res table{{width:100%;border-collapse:collapse;font-size:14px}}
.res th{{text-align:left;color:var(--mut);font-weight:500;border-bottom:1px solid var(--line);padding:4px 8px}}.res td{{padding:5px 8px;border-bottom:1px solid var(--line)}}.res td.g{{font-weight:600}}
</style></head><body><div class="w"><img src="{_logo_data_uri()}" alt="SCART" style="width:min(520px,100%);height:auto;margin-bottom:14px;display:block"><h1>{html.escape(st['run_name'])}</h1>
<div class="sub">{html.escape(st['cancer_type'])} · started {html.escape(st['started'])} · elapsed {fmt_t(st['elapsed'])}{' · finished' if st['finished'] else ''}</div>
<div class="top"><div class="t">Overall<span class="pill">{overall * 100:.0f}%</span></div><div class="track" style="margin-top:8px"><div class="fill" style="width:{overall * 100:.0f}%"></div></div></div>
{''.join(cards)}{_results_html(run_dir)}<pre>{html.escape(chr(10).join(st.get('tail', [])))}</pre>
{('<p style="color:var(--bad)">' + html.escape(st['error']) + '</p>') if st.get('error') else ''}</div></body></html>"""
    with open(os.path.join(run_dir, out_name), "w", encoding="utf-8") as f:
        f.write(page)


def save(run_dir, st):
    st["elapsed"] = time.time() - st["_t0"]
    for n, s in st["stages"].items():
        if s["state"] == "running":
            s["elapsed"] = time.time() - s["_t0"]
    out = {k: v for k, v in st.items() if not k.startswith("_")}
    out["stages"] = {n: {k: v for k, v in s.items() if not k.startswith("_")} for n, s in st["stages"].items()}
    tmp = os.path.join(run_dir, "status.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for _ in range(30):  # Windows refuses the swap while a viewer has the file open: retry, never crash the run
        try:
            os.replace(tmp, os.path.join(run_dir, "status.json")); break
        except PermissionError:
            time.sleep(0.1)
    write_dashboard(run_dir, out)
    return out


# ----------------------------------------------------------------------------- run
# Windows only: R (SCEVAN's compiled parallelDist step) sometimes dies at random with exit code 0xC0000409 and the
# message "Mingw-w64 runtime failure: 32 bit pseudo relocation ... out of range" (a DLL load-address clash that depends
# on the launch, not on the data). SCART saves every finished SCEVAN batch (scevan_batch_<n>_results.csv) and
# re-uses them, so simply running the stage again resumes where it died. Retried only for exactly this crash.
R_CRASH_CODE = "3221226505"
MAX_R_CRASH_RETRIES = 8


def _r_crashed(run_dir, stage):
    try:
        with open(os.path.join(run_dir, "logs", f"{stage}.log"), encoding="utf-8", errors="replace") as f:
            return f"SCEVAN Rscript exited {R_CRASH_CODE}" in f.read()
    except OSError:
        return False


def run_stage(run_dir, cfg, stage, st):
    attempt = 1
    while True:
        ok = _run_stage_once(run_dir, cfg, stage, st)
        if ok or stage != "module3" or attempt > MAX_R_CRASH_RETRIES or not _r_crashed(run_dir, stage):
            return ok
        log = os.path.join(run_dir, "logs", f"{stage}.log")
        keep = os.path.join(run_dir, "logs", f"{stage}_attempt{attempt}_r_crash.log")
        try:
            os.replace(log, keep)
        except OSError:
            pass
        attempt += 1
        w = st.setdefault("warnings", [])
        w.append(f"R crashed at random (known Windows DLL clash); retrying {stage}, attempt {attempt} - finished SCEVAN batches are reused")
        st["error"] = None


def _run_stage_once(run_dir, cfg, stage, st):
    s = st["stages"][stage]
    s.update(state="running", progress=0.02, _t0=time.time(), elapsed=0)
    log_path = os.path.join(run_dir, "logs", f"{stage}.log")
    script = os.path.join(run_dir, f"_stage_{stage}.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(stage_code(stage, cfg))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-u", script], cwd=run_dir, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail, stop = [], threading.Event()
    marks = [(re.compile(p), fr) for p, fr in MARKERS[stage]]

    def pump():
        with open(log_path, "w", encoding="utf-8") as log:
            for line in proc.stdout:
                log.write(line); log.flush()
                line = line.rstrip()
                if not line.strip():
                    continue
                if WARN_RX.search(line):
                    w = st.setdefault("warnings", [])
                    if line[:160] not in w:
                        w.append(line[:160])
                tail.append(line); del tail[:-25]
                st["last_line"], st["tail"] = line, list(tail)
                if stage == "module2" and re.search(r"^\W*\S* ?\S+ \(.*\) completed", line.strip()):
                    s["_done_methods"] = s.get("_done_methods", 0) + 1       # PopV runs ~8 methods
                    s["progress"] = max(s["progress"], min(0.92, .25 + .08 * s["_done_methods"]))
                for rx, fr in marks:
                    if rx.search(line) and fr > s["progress"]:
                        s["progress"] = fr
        stop.set()

    t = threading.Thread(target=pump, daemon=True); t.start()
    last_print = 0
    while not stop.is_set():
        time.sleep(1.0)
        # creep so the bar never looks frozen, but never claim more than 97%
        s["progress"] = min(0.97, s["progress"] + 0.0004)
        save(run_dir, st)
        if time.time() - last_print > 20:
            print(status_block(save(run_dir, st)), flush=True); last_print = time.time()
    rc = proc.wait()
    if rc == 0:
        s.update(state="done", progress=1.0, elapsed=time.time() - s["_t0"])
        return True
    s.update(state="failed", elapsed=time.time() - s["_t0"])
    st["error"] = f"{stage} failed (exit {rc}). See logs/{stage}.log. Last line: {st.get('last_line', '')}"
    return False


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252 and cannot print the bars
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--stage", default="all", help="all | " + " | ".join(STAGES))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--watch", action="store_true", help="redraw the status card live until the run finishes")
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)

    if a.watch:  # read-only live view; safe to run in a second terminal while the run is going
        p = os.path.join(run_dir, "status.json")
        last = None
        while True:
            try:
                d = json.load(open(p, encoding="utf-8"))
                for s_ in d["stages"].values():
                    s_.setdefault("elapsed", 0)
                d["_t0"] = 0
                txt = status_block(d)
                NL, ESC = chr(10), chr(27)
                tail = NL.join("  " + x[:118] for x in d.get("tail", [])[-18:])
                note = "FINISHED" if d.get("finished") else "(live - updates every 2 s, Ctrl+C to close)"
                frame = ESC + "[2J" + ESC + "[H" + txt + NL + NL + tail + NL + NL + note
                if frame != last:
                    print(frame, flush=True); last = frame
                if d.get("finished"):
                    return
            except (OSError, ValueError):
                pass  # status.json is being rewritten; try again
            time.sleep(2)

    if a.status:
        p = os.path.join(run_dir, "status.json")
        if not os.path.exists(p):
            sys.exit("No status.json yet.")
        d = json.load(open(p, encoding="utf-8"))
        for s in d["stages"].values():
            s.setdefault("elapsed", 0)
        d["_t0"] = 0
        print(status_block(d)); return

    cfg = load_config(run_dir)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    todo = cfg["stages"] if a.stage == "all" else [a.stage]
    st = {"run_name": cfg.get("run_name", os.path.basename(run_dir)), "cancer_type": cfg["cancer_type"],
          "started": datetime.now().strftime("%Y-%m-%d %H:%M"), "finished": False, "error": None,
          "last_line": "", "tail": [], "_t0": time.time(), "elapsed": 0,
          "stages": {n: {"state": "pending", "progress": 0.0, "elapsed": 0, "_t0": 0} for n in cfg["stages"]}}
    for n in cfg["stages"]:
        if n in todo and not a.force and DONE_FILES[n](run_dir, cfg):
            st["stages"][n].update(state="done", progress=1.0)
        elif n not in todo and DONE_FILES[n](run_dir, cfg):
            st["stages"][n].update(state="done", progress=1.0)
    save(run_dir, st)
    print(f"Dashboard: {os.path.join(run_dir, 'dashboard.html')}", flush=True)
    for n in cfg["stages"]:
        if n not in todo or st["stages"][n]["state"] == "done":
            continue
        if not run_stage(run_dir, cfg, n, st):
            st["finished"] = True; print(status_block(save(run_dir, st))); sys.exit(1)
        save(run_dir, st)
    st["finished"] = True
    print(status_block(save(run_dir, st)))


if __name__ == "__main__":
    main()
