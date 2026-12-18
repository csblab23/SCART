# SCART reference for Claude (read the part you need)

## Part A - Parameters: every question, default and plain-English meaning


Claude: ask these as a short, friendly form - **not** all at once. Group them (Data → Safety → Strictness →
Speed), show the default for each, and accept "use defaults". Never invent a value the user did not choose;
a default is only used if the user says so. Always echo the final settings back before starting.

Defaults below are the values recommended in the SCART tutorial. Where the code's own default differs, it is noted -
`scart_runner.py` always passes the tutorial value explicitly, so runs are reproducible.

## 1. What the user must tell you (no default)

| Ask | Why | Config key |
|---|---|---|
| Cancer type (e.g. "ovarian") | Picks the healthy tissue reference. One cancer type per run. | `cancer_type` (key from `reference_files.json`, e.g. `ovary_cancer`) |
| Data source: a GEO ID (`GSExxxxxx`), one or more `.h5ad` paths, or both | Must be **raw integer counts**, not normalised | `inputs` |
| Single genes, gene pairs, or both | Decides whether Module 4a, 4b or both run | `stages` |
| Where the downloaded reference files are (or permission to download them) | See "Files" below | `tabula_reference`, `atlas.*_path` |

If the cancer isn't in `reference_files.json`, SCART still runs, but the user must supply their own healthy reference - tell them.
Module 3 analyses only the cells of the tumour's tissue of origin: by default the built-in Tabula Sapiens labels of the cancer type
(`CANCER_TARGET_LABELS` in `SCART/geo_fetcher.py`, any of them = OR). The user can replace them with their own `target_cell_labels`
(see CLAUDE.md, Module 3). The subtype table is `SCART/external/cancer_to_TabulaSapiens_v2_tissues.xlsx`.

## 2. Files the user must have (give exact filenames and full paths)

1. **Tabula Sapiens tissue reference** - one file for the cancer type, name from `reference_files.json`
   (ovary: `Ovary_TSP1_30_version2d_10X_smartseq_scvi_Nov262024.h5ad`, ~GBs). Source: https://doi.org/10.6084/m9.figshare.27921984.
   Used in Module 2 *and* Module 3. Do not rename.
2. **Healthy atlases for safety scoring** (Zenodo, not bundled): `hpa_alltissues_geosketch_10k.h5ad` and
   `tabula_sapiens_alltissues_10k.h5ad`. Do not rename. Only the one(s) you use are needed (`atlas.mode`).
3. **The user's own `.h5ad`** only if they are not using a GEO ID.

**The user downloads these manually; Claude only asks for the full local path of each** (with a one-line reason: Tabula tissue file = normal baseline for PopV annotation and SCEVAN; HPA / Tabula atlases = healthy maps for safety). Claude never downloads them.

## 3. Quality filter (Module 1) - ask once

| Parameter | Default | Plain-English meaning | Change when |
|---|---|---|---|
| `min_genes` | 200 | drop cells with fewer detected genes (empty droplets) | 100-500 reasonable |
| `max_mt` | 40 | drop cells with >40 % mitochondrial reads (dying cells) | 20-50 reasonable |
| `exclude_gsm_ids` | none | GEO samples to leave out (e.g. engineered CAR-T products, non-tumour) | the dataset mixes in unwanted samples |
| `batch_key` | GSM ID | what counts as a "batch" for correction | one GSM pools several donors, or own h5ad has a donor column |
| `manual_annotation_col` | none | column holding the user's own cell-type labels → **skips Module 2**. If none of the labels matches the built-in list, give `target_cell_labels` (exact spelling); a single label is used automatically | user already annotated cells |
| `target_cell_labels` | none (= built-in labels of the cancer type) | list of the user's own labels; **replaces** the built-in list in every later step | flagged subtype, ear_cancer, or the built-in list is not the cells wanted |

## 4. Annotation (Module 2)

| Parameter | Default | Meaning |
|---|---|---|
| `popv.nsamples` | 300 | reference cells per cell type. ↑ = better but more RAM. ↓ if memory errors |
| `popv.seed` | 0 | reproducibility |

## 5. Malignant cells & candidate genes (Module 3) - the main "strictness" knobs

| Parameter | Default | Meaning | Guidance to give the user |
|---|---|---|---|
| `malignant_strategy` | `intersection` | both scMalignantFinder **and** SCEVAN must call a cell malignant | recommended; `scMalignant` = faster, less specific |
| `log2fc_threshold` | **2.0** (code default is 1.0) | min fold-change tumour vs rest; 2 ≈ 4× higher | ↑3.0 = shorter, stricter list; ↓0.5-1.0 if too few genes |
| `pval_adj_threshold` | 0.05 | max adjusted p-value | leave alone |
| `cc_score_threshold` | 0.5 | Cancer Composition Score (tumour vs healthy z-score) | 1.0+ stricter; 0-0.3 lenient |
| `min_malignant_per_sample` | 100 | samples with fewer malignant cells are dropped | lower for small datasets |
| `scevan_ref_max_cells` | **100** (code default 500) | healthy cells given to SCEVAN | 200-500 if ≥32 GB RAM |
| `scevan_batch_size` | 3000 | tumour cells per SCEVAN batch | 1000-1500 if memory errors |
| `scevan_par_cores` | 1 | CPU cores for SCEVAN | set to the machine's cores (ask / detect) - big speed-up |
| `scevan_organism` | human | `mouse` for mouse data | |
| `scevan_subclones` | false | subclone detection (slow) | leave false |
| `run_cancer_composition` | true | the Harmony tumour-vs-healthy score | leave true |

Final candidate genes = DEG ∩ Cancer-Composition ∩ surfaceome (GESP list). If the final count is tiny or zero,
the fix is to loosen `log2fc_threshold` / `cc_score_threshold`, not to rerun everything blindly.

## 6. Safety & scoring (Module 4a single / 4b pairs)

| Parameter | Default | Meaning | Guidance |
|---|---|---|---|
| `atlas.mode` | `both` | safety vs `hpa`, `tabula`, or `both` (RRA-combined) | `both` recommended; one atlas is fine if only one file is available |
| `atlas.safety_threshold` | 0.9 | fraction of healthy cells that must NOT express the target | 0.95 very strict; 0.8 exploratory only |
| `atlas.rra_efficacy_threshold` | 0.7 | must pass in both atlases to enter RRA (`both` only) | |
| `atlas.rra_safety_threshold` | 0.9 | same, for safety | |

**Hidden extra safety filter (not in the website docs):** after scoring, each atlas result is also filtered
*tissue by tissue* - a candidate is dropped if its safety is < **75 %** in any Tier-1 vital tissue
(heart, brain, lung, liver, kidney, vasculature, retina; Tabula: Heart, Lung, Liver, Kidney, Vasculature) or < **60 %**
in any Tier-2 tissue (blood, bone marrow, pancreas, gut, skin, …). A gene absent from the atlas is removed.
These are constants (`TIER1_MIN`, `TIER2_MIN`) in `one_gene_combination.py` / `two_gene_combination.py`; tell the user they
exist and that changing them means editing the code, not a run setting.

## 7. Two-gene search (Module 4b only) - speed vs thoroughness

| Preset | `pop_size` | `Gmax` | `patience` | `n_runs` | Use |
|---|---|---|---|---|---|
| Quick look | 200 | 20 | 10 | 2 | laptop sanity check |
| **Standard (default)** | 1000 | 100 | 50 | 10 | recommended |
| Thorough | 2000 | 200 | 100 | 10 | workstation / HPC |

`n_jobs` = parallel seeds (default = `n_runs`). Set it to ≤ the machine's CPU cores. Gates searched: `A & B` (both),
`A | B` (either), `A &! B` (A present, B absent). The GA also has island settings (`n_islands`, `Rrep`, …); the
website describes 4 islands / Rrep 0.1 but the code defaults are 8 islands / Rrep 0.15 / migrate every 20 -
leave at code defaults unless the user has a reason.

## 8. Rough time & resource expectations (from the tutorial)

Module 1: 5-30 min · Module 2: 30-120 min · Module 3: 45-210 min · 4a: 5-15 min · 4b: 30-240 min.
Needs ≥16 GB RAM (32 GB+ recommended), ≥20 GB free disk. Say this up front and let the user decide whether to continue.


## Part B - Troubleshooting: known failures and fixes


Fix what is safe, explain in one plain sentence, and ask before retrying anything long. Never edit SCART's source,
never delete a run folder. Full logs: `<run>/logs/<stage>.log`.

| Symptom | Cause | Fix |
|---|---|---|
| `import SCART` / torch fails with a DLL error (Windows) | Wrong torch wheel, or VC++ Redistributable missing | Ask the user to install the Microsoft Visual C++ Redistributable; then `pip uninstall torch -y` + `pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu` |
| Crash / segfault on import on a CPU-only Linux box | triton | Already stubbed in `SCART/__init__.py`; make sure SCART is imported *first* in the script (the runner does) |
| `pip` resolver loops on jax / scipy / numpy | Version pins | Follow the Linux pre-pin block on the Installation page (numpy<2, scipy==1.12.0, jax[cpu]==0.4.23 …) |
| annoy fails to build (Windows) | No wheel | `conda install -c conda-forge python-annoy -y`, then rerun `python -m SCART.install --os windows --yes` (registers it with pip) |
| `Rscript not found` / SCEVAN or RobustRankAggreg missing | R not in `scart_env` | `python -m SCART.install --os <os> --yes`; verify with `Rscript --vanilla -e "library(SCEVAN, lib.loc=.Library); library(RobustRankAggreg, lib.loc=.Library)"` (the env's OWN library only) |
| Ontology error in Module 2 (`cl.obo` looks like a tiny text file) | Git-LFS pointer instead of the real file | `python -m SCART.install` re-downloads it (`download_cl_obo`); the clone must not be a partial one |
| Module 1: no tumour samples found / wrong samples | GEO titles don't contain tumour keywords, or CAR-T products are in the set | Show the printed sample list; ask which GSMs to drop → `exclude_gsm_ids`; unspecified samples are not used |
| Module 1: data not raw counts | Normalised h5ad / GEO matrix | Stop - ask for raw counts. SCART normalises internally |
| Module 2 tries to download ~4 GB | `tabula_reference` missing from the config | Provide the local path (never let it silently auto-download) |
| Module 2 out of memory | `nsamples` too high | Lower `popv.nsamples` (e.g. 150), close other programs |
| Module 3: "None of the built-in labels for '<type>' ... was found" (also `ear_cancer`) | Tabula Sapiens has no label for this tumour's cell of origin, or the data uses other label names | Ask the user which labels to analyse; set `target_cell_labels` to the exact labels printed from `popv_majority_vote_prediction` |
| Module 3: a label "not found ... did you mean" | Own label misspelt (case/space/punctuation must match exactly) | Copy the label exactly from the printed list; give a list, a label containing a comma is ONE entry |
| Module 4b: "has no downregulated-gene data (uns['down_gene_names'])" | `final_tumor.h5ad` was made by an older SCART | Re-run Module 3 once (`--force` on `module3`), then Module 4a/4b again |
| Module 4b "A &! B" missing from the results | Module 3 found no downregulated surfaceome genes | Expected: only `A & B` / `A \| B` are searched; tell the user, or loosen `log2fc_threshold` / `pval_adj_threshold` and re-run Module 3 |
| Module 3 out of memory in SCEVAN | batches too big | `scevan_batch_size` 1000-1500, `scevan_ref_max_cells` 100 |
| Module 3 very slow | `scevan_par_cores`=1 | Set to the machine's core count (leave 1-2 free); `scMalignant` strategy is the fast, less specific fallback |
| Module 3 yields ~0 final genes | thresholds too strict for the dataset | Re-run Module 3 only with lower `log2fc_threshold` (1.0) / `cc_score_threshold` (0.0-0.3); say what changed |
| samples dropped in Module 3 | fewer than `min_malignant_per_sample` malignant cells | Expected; lower the value only if the user accepts weaker samples |
| 4a/4b `Could not find the 'hpa' atlas` | wrong path / renamed file | Use the exact filename, pass full path in `atlas.*_path` |
| 4a/4b stops: atlas lacks required tissues | wrong / modified atlas file | Re-download the original from Zenodo; do not edit it |
| 4a/4b: RRA step error mentioning R / rpy2 | R not found by rpy2 | Run inside `scart_env`; confirm `RobustRankAggreg` installs; set `R_HOME` to the env's R if needed |
| 4b slow / machine freezes | `n_jobs` > cores | Lower `n_jobs`, or use the Quick preset first |
| Results from "the wrong dataset" | Two runs shared a folder | Start a fresh run folder; treat the mixed one as invalid |
| Run stopped by closing the laptop / terminal | process killed | Rerun the same command in the same folder - finished stages are skipped |
| Module 2 dies suddenly, exit code `3221225477` (0xC0000005 "access violation"), last log line "Integrating data with bbknn" | Windows: with `pandas` 1.5.x, building an `annoy` index after importing pandas crashes (PopV's bbknn does exactly that). `claude/scart_preflight.py` shows `annoy_pandas_probe: crash` | Test in a clone: `conda create -n scart_env_test --clone scart_env -y`, then in the clone `pip install "pandas==2.1.4" "scanpy==1.11.5" "anndata==0.10.8"` (pip warns that PopV declares `pandas<2` - expected), re-run preflight until the probe says `ok`, then run Module 2 in the clone. Older scanpy/anndata pins do NOT help and break SCART imports. Apply to the main env only if the user agrees |
| Runner crashes with `PermissionError ... status.json.tmp` | A viewer held `status.json` open while the runner swapped it | Fixed in `scart_runner.py` (retry) and the viewers read with share-delete. Start runs only through `claude/scart_start.py`; if a run's runner died, stop its orphaned `_stage_*.py` python process before restarting |
| `scart_start.py`: "A SCART run is already active" | A previous run in that folder is still going | Check `--status`; wait, or stop it deliberately. Never start two runs in one folder |
| `live.html` does not update | The page writer (`scart_web.py`) ended or the run finished | Restart through `scart_start.py` (finished stages are skipped); the page also stops refreshing once the run is finished |
| Module 4a: `Rscript subprocess for Robust Rank Aggregation failed` / `there is no package called 'RobustRankAggreg'` | Same cause: SCART runs R with `--vanilla`; the package exists only in your user R library (e.g. `%LOCALAPPDATA%\R\win-library\4.4`) or another env, not in this env's own library | `claude/scart_preflight.py --fix-r` installs it automatically before the run (no question to the user). Manual equivalent with THIS env's Rscript: `Rscript --vanilla -e "install.packages('RobustRankAggreg', lib=.Library, repos='https://cloud.r-project.org')"`, re-run preflight until `R_RobustRankAggreg` is true, re-run Module 4a with `--force` |
| Module 3 log: "R package 'SCEVAN' is not installed in the R used by ..." although `library(SCEVAN)` works for you | SCART runs R with `--vanilla`, which ignores other conda envs' R libraries. SCEVAN is installed only in another env (e.g. `infercna`), not in SCART's own R library | Install into the env's own library: `Rscript --vanilla -e "devtools::install_github('miccec/yaGST')"` then `...('AntonioDeFalco/SCEVAN')`. On Windows this compiles C++ and needs Rtools matching your R (`pkgbuild::check_build_tools(debug=TRUE)`); if Rtools is missing, ask the user before copying an already built `SCEVAN` folder from the other env's `library` (worked here across R 4.4 -> 4.5; verify with the preflight). `claude/scart_preflight.py` checks this with `--vanilla` |
| Module 3 log: `'\S' is an unrecognized escape in character string` right after "[SCEVAN] Loading count matrix", then every cell `not.defined` and the final error "All samples have fewer than 100 malignant cells" | SCART writes Windows paths with backslashes into the generated R script | Already handled: `scart_runner.py` makes SCART's paths forward-slashed for Module 3 (no SCART source edit). Always start through `claude/scart_start.py` |
| Module 4a/4b: `'\S' is an unrecognized escape` in the RRA step | Same backslash paths in the generated R script | Already handled: runner forward-slashes paths for 4a and 4b too |
| Module 4b: `An attempt has been made to start a new process before the current process has finished its bootstrapping phase` | Windows starts workers by re-importing the stage script; it needs a `__main__` guard | Already handled in the generated stage script |
| Module 4b: `'NoneType' object has no attribute 'register'` | SCART's GA shares data with workers by fork (Linux/macOS only); Windows workers start empty | Already handled: `claude/scart_winmp.py` gives each worker the data (no SCART source edit) |
| `TypeError: run_preprocessing_pipeline() got an unexpected keyword argument ...` | An older copy of SCART is installed in site-packages and shadows the repo | Already handled: the runner puts the repo's own `SCART` folder first on `sys.path` |
| Status card shows a yellow warning "SCEVAN failed / Falling back" | SCEVAN could not run; SCART silently continues with scMalignantFinder only (or, if SCEVAN ran and failed, with 0 malignant cells under `intersection`) | Do not treat the result as final; fix SCEVAN (rows above) and re-run Module 3 with `--force` into the same run folder, keeping the old `preprocessing_results` renamed |
| Module 3 (Windows): "SCEVAN Rscript exited 3221226505" (0xC0000409), stderr "Mingw-w64 runtime failure: 32 bit pseudo relocation ... out of range", at SCEVAN step "10) Adjust baseline" | R dies at random when it is started from a Python process (also via cmd / PowerShell / Start-Process). Same script, data and install run fine from a normal terminal. Not caused by the R build, Rtools, pipes or env vars (all tested). Cause unknown | `scart_runner.py` retries Module 3 up to 8x for exactly this crash (finished SCEVAN batches are reused) - in our test 8 of 8 retries crashed, so do not rely on it. Reliable route: when the log shows the crash, run the generated driver from the user's Terminal panel (`Rscript --vanilla <run>/preprocessing_results/scevan/run_scevan.R`, uses the saved batches, ~20 min per batch), then `python claude/scart_winr.py --seal <run>/preprocessing_results/scevan` and re-run Module 3 with `--force`: `scart_winr.py` reuses the results only if a fingerprint of scevan_counts.csv + normal_barcodes.csv matches |
| `Could not find tools necessary to compile a package` when installing SCEVAN on Windows | Rtools missing or older than your R (R 4.5 needs Rtools 4.5) | Ask the user, then install Rtools from cran.r-project.org/bin/windows/Rtools (signed installer). A conda R ships an incomplete compiler (`cannot find dllcrt2.o`): point the build at Rtools with an `R_MAKEVARS_USER` file setting CC/CXX/FC to `C:/rtools45/x86_64-w64-mingw32.static.posix/bin/x86_64-w64-mingw32.static.posix-gcc.exe` (g++, gfortran likewise), with `RTOOLS45_HOME=C:/rtools45` |
