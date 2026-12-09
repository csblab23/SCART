"""
scart_winr.py - make SCEVAN usable on Windows without editing SCART.

Problem (Windows only): R (SCEVAN's compiled parallelDist step) dies at random - exit code 0xC0000409, message
"Mingw-w64 runtime failure: 32 bit pseudo relocation ... out of range" - when R is started from a Python process
(directly, or through cmd / PowerShell). Started from an interactive terminal, the very same script, data and install
run to the end every time. We could not find the cause (not the R build, compiler, pipe, or environment variables).

What this module does: `install(preprocessing)` replaces `subprocess.run` inside SCART's preprocessing module with a
wrapper that, for SCEVAN's driver script (`Rscript ... run_scevan.R`) ONLY, first looks for results that were computed by
running that same driver from a normal terminal on byte-identical inputs. If they are there, the crashing launch is
skipped (the driver would only have loaded the saved batch files and combined them). Otherwise R is started normally.

How the results get there (done by Claude, see CLAUDE.md "SCEVAN on Windows"):
    1. Module 3 runs; SCART writes <run>/preprocessing_results/scevan/{scevan_counts.csv, normal_barcodes.csv, run_scevan.R}.
    2. Run the driver from the user's Terminal panel (a normal interactive launch): `Rscript --vanilla run_scevan.R`.
       It finishes with scevan_full_results.csv + scevan_malignant_cells.csv in the same folder.
    3. `python claude/scart_winr.py --seal <scevan folder>` stores a fingerprint of the inputs next to the results.
    4. Re-run Module 3: this wrapper sees results whose fingerprint matches the inputs and reuses them.
Nothing is reused unless the fingerprint of scevan_counts.csv + normal_barcodes.csv matches exactly.
"""
import hashlib
import os
import subprocess
import sys
import types

SEAL = "scevan_inputs.sha256"
RESULTS = ("scevan_full_results.csv", "scevan_malignant_cells.csv")


def _fingerprint(folder):
    h = hashlib.sha256()
    for name in ("scevan_counts.csv", "normal_barcodes.csv"):
        with open(os.path.join(folder, name), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        h.update(name.encode())
    return h.hexdigest()


def seal(folder):
    """Record that the results in `folder` belong to the inputs currently in `folder`."""
    missing = [n for n in RESULTS + ("scevan_counts.csv", "normal_barcodes.csv") if not os.path.exists(os.path.join(folder, n))]
    if missing:
        raise SystemExit("cannot seal, missing: " + ", ".join(missing))
    with open(os.path.join(folder, SEAL), "w") as f:
        f.write(_fingerprint(folder))
    print("sealed", folder)


def _reusable(folder):
    try:
        if not all(os.path.exists(os.path.join(folder, n)) for n in RESULTS + (SEAL,)):
            return False
        return open(os.path.join(folder, SEAL)).read().strip() == _fingerprint(folder)
    except OSError:
        return False


def _wrap(real_run):
    def run(args, *a, **kw):
        try:
            is_driver = (isinstance(args, (list, tuple)) and os.path.basename(str(args[0])).lower().startswith("rscript")
                         and os.path.basename(str(args[-1])).lower() == "run_scevan.R".lower())
        except Exception:
            is_driver = False
        if is_driver:
            folder = os.path.dirname(os.path.abspath(str(args[-1])))
            if _reusable(folder):
                return subprocess.CompletedProcess(
                    args, 0, "SCEVAN results reused: computed by this same driver run from a normal terminal on "
                             "byte-identical inputs (fingerprint matches).\nDone!\n", "")
        return real_run(args, *a, **kw)
    return run


def install(preprocessing_module):
    """Call once, right after `from SCART import preprocessing`. Windows only."""
    if os.name != "nt":
        return
    proxy = types.SimpleNamespace(**{k: getattr(subprocess, k) for k in dir(subprocess) if not k.startswith("__")})
    proxy.run = _wrap(subprocess.run)
    preprocessing_module.subprocess = proxy


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--seal":
        seal(sys.argv[2])
    else:
        sys.exit("usage: python scart_winr.py --seal <preprocessing_results/scevan folder>")
