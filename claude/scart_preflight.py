#!/usr/bin/env python
"""
scart_preflight.py - read-only readiness check Claude runs before touching anything.

    python claude/scart_preflight.py                       # machine + install check
    python claude/scart_preflight.py --run-dir <dir>       # + check the run folder is isolated
    python claude/scart_preflight.py --config <run_config.json>   # + check every input file exists

Prints a JSON report to stdout (Claude reads it) and a short human summary to stderr.
Read-only, except with --fix-r: then it installs the R package RobustRankAggreg (small, pure R) into the
environment's OWN R library when it is missing - no question to the user, it is a required part of SCART.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCART_LEFTOVERS = ["GSE_data", "popv_results", "preprocessing_results", "input_tumor.h5ad", "combined_tumor.h5ad",
                   "final_tumor.h5ad", "popv_reference"]


def ram_gb():
    try:
        if platform.system() == "Windows":
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("p", ctypes.c_ulong), ("tp", ctypes.c_ulonglong),
                            ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.tp / 2**30, 1)
        if platform.system() == "Darwin":
            return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
        with open("/proc/meminfo") as f:
            return round(int(f.readline().split()[1]) / 2**20, 1)
    except Exception:
        return None


def env_with_scart_env_on_path():
    """PATH with this python's conda env first (Windows R needs <env>/Library/bin for its DLLs)."""
    root = sys.prefix
    extra = [root] + [os.path.join(root, *x) for x in (("Library", "bin"), ("Scripts",), ("bin",), ("Lib", "R", "bin"))
                      if os.path.isdir(os.path.join(root, *x))]
    return dict(os.environ, PATH=os.pathsep.join(extra + [os.environ.get("PATH", "")]))


def importable(mod):
    r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir"); ap.add_argument("--config")
    ap.add_argument("--fix-r", action="store_true", help="auto-install RobustRankAggreg into this env's own R library if missing")
    a = ap.parse_args()
    rep = {"os": platform.system(), "python": platform.python_version(), "cpus": os.cpu_count(), "ram_gb": ram_gb(),
           "free_disk_gb": round(shutil.disk_usage(a.run_dir or REPO if os.path.exists(a.run_dir or REPO) else REPO).free / 2**30, 1),
           "conda": bool(shutil.which("conda") or shutil.which("mamba")), "git": bool(shutil.which("git")),
           "rscript": bool(shutil.which("Rscript", path=env_with_scart_env_on_path()["PATH"])), "conda_env": os.environ.get("CONDA_DEFAULT_ENV"), "problems": [], "warnings": []}
    p = rep["problems"]; w = rep["warnings"]
    if not rep["git"]: p.append("git not found")
    if not (3, 9) <= sys.version_info[:2] <= (3, 11): w.append(f"Python {rep['python']}: SCART supports 3.10 (3.9-3.11 range in setup.py)")
    if rep["conda_env"] != "scart_env": w.append(f"Active conda env is {rep['conda_env']!r}, expected 'scart_env'")
    if rep["ram_gb"] and rep["ram_gb"] < 16: p.append(f"Only {rep['ram_gb']} GB RAM; SCART needs >=16 GB (32 GB+ recommended)")
    elif rep["ram_gb"] and rep["ram_gb"] < 32: w.append("16-32 GB RAM: lower scevan_batch_size / nsamples if memory errors appear")
    if rep["free_disk_gb"] < 20: p.append(f"Only {rep['free_disk_gb']} GB free; need >=20 GB (more for big GEO downloads)")
    ok, err = importable("SCART")
    rep["scart_importable"] = ok
    if not ok and not rep["conda"]: p.append("conda/mamba not found and SCART not installed - install Miniconda first")
    if not ok: w.append("SCART not importable in this python (not installed yet, or wrong env): " + err)
    else:
        for mod in ("scanpy", "popv", "scvi", "rpy2"):
            o, e = importable(mod)
            if not o: p.append(f"{mod} fails to import: {e}")
    # Known Windows crash: with some pandas builds, building an annoy index after importing pandas dies with an access
    # violation (this is exactly what PopV's bbknn step does in Module 2). Probe it in a throwaway process.
    probe = "; ".join([
        "import pandas, numpy as np",
        "from annoy import AnnoyIndex",
        "d = np.random.rand(2000, 50).astype('float32')",
        "t = AnnoyIndex(50, 'euclidean')",
        "[t.add_item(i, d[i, :]) for i in range(2000)]",
        "t.build(10)",
    ])
    pr = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    rep["annoy_pandas_probe"] = "ok" if pr.returncode == 0 else f"crash (exit {pr.returncode})"
    if pr.returncode != 0 and "No module named" not in pr.stderr:
        p.append("annoy crashes after importing pandas in this environment - PopV (Module 2) would die at its bbknn step. "
                 "See claude/REFERENCE.md (Part B) ('access violation' row) for the tested fix.")
    if not rep["rscript"]: w.append("Rscript not on PATH (SCEVAN + RobustRankAggreg need R inside scart_env)")
    else:
        for lib in ("SCEVAN", "RobustRankAggreg"):
            rs = shutil.which("Rscript", path=env_with_scart_env_on_path()["PATH"])
            r = subprocess.run([rs, "--vanilla", "-e", f"library({lib}, lib.loc=.Library)"], capture_output=True, text=True, env=env_with_scart_env_on_path())
            if r.returncode and lib == "RobustRankAggreg" and a.fix_r:
                sys.stderr.write("Installing RobustRankAggreg into this environment's own R library ...\n")
                subprocess.run([rs, "--vanilla", "-e", "install.packages('RobustRankAggreg', lib=.Library, repos='https://cloud.r-project.org')"],
                               capture_output=True, text=True, env=env_with_scart_env_on_path())
                rep["R_RobustRankAggreg_auto_installed"] = True
                r = subprocess.run([rs, "--vanilla", "-e", f"library({lib}, lib.loc=.Library)"], capture_output=True, text=True, env=env_with_scart_env_on_path())
            rep[f"R_{lib}"] = r.returncode == 0
            if r.returncode:
                hint = ("Fix: run preflight with --fix-r (installs it automatically), or with THIS environment's Rscript: Rscript --vanilla -e "
                        "\"install.packages('RobustRankAggreg', lib=.Library, repos='https://cloud.r-project.org')\""
                        if lib == "RobustRankAggreg" else "See claude/REFERENCE.md (Part B) 'SCEVAN not installed'")
                p.append(f"R package {lib} is not installed in THIS environment's own R library "
                         "(SCART runs R with --vanilla, so a copy that only lives in another conda env or in your user R library does not count). " + hint)
    if a.run_dir:
        rd = os.path.abspath(a.run_dir)
        if os.path.normcase(rd) in (os.path.normcase(REPO), os.path.normcase(os.path.join(REPO, "SCART"))):
            p.append("Run folder must not be the SCART repo folder itself.")
        if os.path.isdir(rd):
            left = [x for x in SCART_LEFTOVERS if os.path.exists(os.path.join(rd, x))]
            if left and not os.path.exists(os.path.join(rd, "run_config.json")):
                p.append(f"Run folder already holds SCART files from another run ({', '.join(left)}). Use a NEW folder.")
        rep["run_dir"] = rd
    if a.config:
        cfg = json.load(open(a.config, encoding="utf-8"))
        need = []
        if "module2" in cfg["stages"] or "module3" in cfg["stages"]:
            need.append(("tabula_reference", cfg.get("tabula_reference")))
        if any(s in cfg["stages"] for s in ("module4a", "module4b")):
            m = cfg["atlas"]["mode"]
            if m in ("hpa", "both"): need.append(("hpa_path", cfg["atlas"].get("hpa_path")))
            if m in ("tabula", "both"): need.append(("tabula_path", cfg["atlas"].get("tabula_path")))
        for i in cfg["inputs"]:
            if str(i).lower().endswith(".h5ad"): need.append(("input h5ad", i))
        for label, path in need:
            if not path or not os.path.exists(path): p.append(f"Missing file for {label}: {path}")
        # atlases: SCART's tissue-safety filter needs ALL 25 (HPA) / 19 (Tabula) tier tissues in obs['tissue'] (or 'batch_label')
        for key, n_exp in (("hpa_path", 25), ("tabula_path", 19)):
            path = cfg["atlas"].get(key)
            if path and os.path.exists(path) and cfg["atlas"]["mode"] in ("both", key.split("_")[0]):
                try:
                    import h5py
                    with h5py.File(path, "r") as h:
                        g = h["obs"]["tissue"]
                        n = len(g["categories"][:]) if hasattr(g, "keys") else None
                    rep[f"{key}_n_tissues"] = n
                    if n is not None and n < n_exp: p.append(f"{key}: atlas has {n} tissues, SCART needs {n_exp}")
                except Exception as e:
                    w.append(f"Could not inspect {key} ({e.__class__.__name__}); SCART will stop later if tissues are missing")
        rep["inputs_checked"] = [x[0] for x in need]
    rep["ready"] = not p
    print(json.dumps(rep, indent=2))
    sys.stderr.write(("READY" if rep["ready"] else "NOT READY") + "\n" + "\n".join("  ✘ " + x for x in p) + "\n" + "\n".join("  ! " + x for x in w) + "\n")


if __name__ == "__main__":
    main()
