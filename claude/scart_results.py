"""scart_results.py - reads the final Single / Dual CAR-T target tables of a run (read-only, standard library only).

Used by the live web page (scart_runner.write_dashboard) and the live terminal view (scart_watch).
Names shown to users are always "Single CAR-T target" and "Dual CAR-T target".
"""
import csv
import os

SINGLE_TITLE = "Single CAR-T target"
DUAL_TITLE = "Dual CAR-T target"


def _read(path):
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _first(run_dir, names):
    for n in names:
        p = os.path.join(run_dir, n)
        if os.path.exists(p):
            return _read(p)
    return []


def _f(row, *keys):
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            try:
                return float(v)
            except ValueError:
                pass
    return None


def _fmt(x):
    return "–" if x is None else f"{x:.2f}"


def _avg(a, b):
    v = [x for x in (a, b) if x is not None]
    return sum(v) / len(v) if v else None


def _pair_label(a, b, gate):
    """"A | B" -> "BCAM | EPCAM", "A & B" -> "BCAM & EPCAM", "A &! B" -> "BCAM &! EPCAM" (always the real gate)."""
    g = (gate or "A | B").strip()
    toks = g.split()
    if "A" in toks and "B" in toks:
        return " ".join(a if t == "A" else b if t == "B" else t for t in toks)   # token-wise, so gene names are never re-edited
    return f"{a} | {b}"


def load_results(run_dir, top=10):
    """-> {"single": [row dicts], "dual": [row dicts]} with display keys; empty list when not available yet."""
    single = _first(run_dir, ["final_single_gene_candidates_RRA_HPA_Tabula.csv", "single_gene_results_hpa_tissue_filtered.csv",
                              "single_gene_results_tabula_tissue_filtered.csv", "single_gene_results_hpa.csv",
                              "single_gene_results_tabula.csv"])
    dual = _first(run_dir, ["final_candidates_RRA_HPA_Tabula.csv", "two_gene_hof_hpa.csv", "two_gene_hof_tabula.csv"])
    out = {"single": [], "dual": []}
    for i, r in enumerate(single[:top], 1):
        eff = _f(r, "hpa_efficacy", "tabula_efficacy", "Efficacy", "efficacy")
        out["single"].append({"rank": r.get("RRA_Rank") or str(i), "target": r.get("Gene") or r.get("gene") or "?",
                              "gate": "", "efficacy": _fmt(eff),
                              "safety": _fmt(_f(r, "hpa_safety", "Safety", "safety")),
                              "safety2": _fmt(_f(r, "tabula_safety")),
                              "avg_safety": _fmt(_avg(_f(r, "hpa_safety", "Safety", "safety"), _f(r, "tabula_safety")))})
    for i, r in enumerate(dual[:top], 1):
        gate = r.get("gate") or r.get("LogicGates") or ""
        if "geneA" in r:
            a, b = r["geneA"], r["geneB"]
        else:
            gl = [x.strip(" '\"") for x in str(r.get("Genes", "?")).strip("[]").split(",")]
            a, b = (gl + ["?", "?"])[:2]
        pair = _pair_label(a, b, gate)
        out["dual"].append({"rank": r.get("RRA_Rank") or str(i), "target": pair,
                            "gate": "",
                            "efficacy": _fmt(_f(r, "hpa_efficacy", "tabula_efficacy", "Efficacy")),
                            "safety": _fmt(_f(r, "hpa_safety", "Safety")),
                            "safety2": _fmt(_f(r, "tabula_safety")),
                            "avg_safety": _fmt(_avg(_f(r, "hpa_safety", "Safety"), _f(r, "tabula_safety")))})
    return out
