"""Windows support for SCART's two-gene genetic algorithm (Module 4b) - no SCART source edit.

SCART's GA keeps its data (tumour/healthy gene columns, DEAP toolbox) in module-level variables and
parallelises over seeds with joblib's "multiprocessing" backend.  That only works where worker processes
are forked (Linux/macOS).  Windows starts workers fresh ("spawn"), so every worker would see empty
variables (error: 'NoneType' object has no attribute 'register').

install(module) replaces the module's `Parallel` with a small pool whose workers receive those variables
first, so the unchanged SCART code runs correctly in parallel on Windows.
"""
import multiprocessing as mp
import importlib

# _n_up / _has_down: size of the upregulated gene pool and whether "A & !B" is searched (newer SCART; absent in older ones)
_STATE_NAMES = ("_gene_names", "_n_genes", "_safety_thresh", "_tumor_cols", "_healthy_cols", "_n_up", "_has_down")


def _worker_init(module_name, state):
    m = importlib.import_module(module_name)
    for k, v in state.items():
        setattr(m, k, v)
    m._init_deap(state["_n_genes"])


def _call(func, args, kwargs):
    return func(*args, **kwargs)


class _SpawnParallel:
    def __init__(self, module, n_jobs=None, **_ignored):
        self.module, self.n_jobs = module, n_jobs

    def __call__(self, iterable):
        tasks = list(iterable)                         # joblib.delayed(f)(*a, **k) -> (f, a, k)
        state = {k: getattr(self.module, k) for k in _STATE_NAMES if hasattr(self.module, k)}
        n = max(1, min(self.n_jobs or len(tasks), len(tasks)))
        ctx = mp.get_context("spawn")
        with ctx.Pool(n, initializer=_worker_init, initargs=(self.module.__name__, state)) as pool:
            pending = [pool.apply_async(_call, t) for t in tasks]
            return [p.get() for p in pending]


def install(module):
    import os
    if os.name != "nt":
        return
    module.Parallel = lambda n_jobs=None, **kw: _SpawnParallel(module, n_jobs)
