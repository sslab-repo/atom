"""Search Orchestrator v1: random sampling + successive-halving (SHA batches)
over the module fidelity ladder, under a wall-clock/trial budget (ADR-0006).

Strategy note: v1 hard-codes random+SHA; the Search registry takes over
strategy selection when strategy modules land (the loop below only touches
modules through the contract, so that swap is local to this file).
"""

from __future__ import annotations

import math
import random
import signal
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from atom.contract import Modality, Module, ModuleKind
from atom.core.dataset import TabularMatrix
from atom.core.evaluation import Evaluator
from atom.core.orchestrator.budget import Budget
from atom.core.orchestrator.pipeline import PipelineSpec, sample_config
from atom.core.task_inference import TaskSpec
from atom.errors import AtomError
from atom.registries import find
from atom.registries.metrics.basic import metric_value

PREPROCESSING_CHAIN = ("impute-simple", "scale")
DEFAULT_BATCH = 9
REDUCTION = 3
MAX_ALL_ERROR_BATCHES = 3  # consecutive batches where every trial fails -> stop
MIN_TRIAL_CAP_S = 2.0  # never cap a trial tighter than this


class TrialTimeout(Exception):
    """A trial ran past the run budget and was interrupted."""


@contextmanager
def _deadline(seconds: float | None):
    """Interrupt the body after `seconds` (SIGALRM). Best-effort enforcement
    of the wall-clock budget: Python delivers the signal between bytecodes, so
    it stops fits that iterate in Python (boosting rounds, epochs, joblib
    waits) but not one long native call. Admission control (`_affordable`) is
    the first line of defence; this is the backstop. No-op off the main
    thread or where SIGALRM is unavailable (Windows)."""
    usable = (seconds is not None and hasattr(signal, "setitimer")
              and threading.current_thread() is threading.main_thread())
    if not usable:
        yield
        return

    def _raise(signum, frame):
        raise TrialTimeout(f"trial interrupted: exceeded the run budget ({seconds:.0f}s left)")

    previous = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.05))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _compact_config(config: dict[str, Any]) -> str:
    """One-line 'k=v,k=v' of a sampled config for the live log (floats trimmed)."""
    parts = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
             for k, v in config.items()]
    return ",".join(parts)


@dataclass
class Trial:
    id: int
    spec: PipelineSpec
    fidelity: float
    seed: int
    status: str = "ok"
    score: float | None = None  # oriented: higher is better
    metrics: dict[str, float] = field(default_factory=dict)
    cost_s: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "pipeline": self.spec.to_dict(), "fidelity": self.fidelity,
            "seed": self.seed, "status": self.status, "score": self.score,
            "metrics": self.metrics, "cost_s": round(self.cost_s, 3), "error": self.error,
        }


class Orchestrator:
    def __init__(
        self,
        task: TaskSpec,
        train: TabularMatrix,
        evaluator: Evaluator,
        budget: Budget,
        seed: int = 0,
        batch_size: int = DEFAULT_BATCH,
        warm_specs: list[PipelineSpec] | None = None,
        include_experimental: bool = False,
        only_methods: set[str] | None = None,
        on_trial: Callable[[Trial], None] | None = None,
    ):
        self.task = task
        self.train = train
        self.evaluator = evaluator
        self.budget = budget
        self.rng = random.Random(seed)
        self.batch_size = batch_size
        self.on_trial = on_trial  # called once per finished trial (live provenance)
        self._queue: list[str] = []  # round-robin method cursor (see _next_methods)
        self._first_cycle = True
        self.archive: list[Trial] = []
        self._next_id = 0
        self._cost: dict[tuple[str, float], tuple[float, int]] = {}  # (method,fid)->(mean,n)
        self._fitted_full: dict[str, tuple[float, Any]] = {}  # spec.key -> (score, fitted)
        self._warm = list(warm_specs or [])  # meta-KB winners: injected first (ADR flywheel)

        self.methods: dict[str, Module] = {
            m.declares().name: m
            for m in find(ModuleKind.METHOD, task.family, Modality(task.modality),
                          include_experimental=include_experimental)
        }
        if only_methods is not None:  # --methods filter: restrict the search
            unknown = only_methods - set(self.methods)
            if unknown:
                raise AtomError(
                    f"--methods: unknown {sorted(unknown)} for {task.family.value}; "
                    f"available: {', '.join(sorted(self.methods))}")
            self.methods = {n: m for n, m in self.methods.items() if n in only_methods}
        elif train.seq_shape is None:
            # Sequence models (conv1d/lstm) only make sense on raw-sequence
            # packages; on plain tabular data they join only when named.
            self.methods = {n: m for n, m in self.methods.items()
                            if "sequence" not in m.declares().tags}
        if not self.methods:
            raise RuntimeError(f"no method modules for {task.family.value}/{task.modality.value}")
        self.preprocessors: dict[str, Module] = {
            m.declares().name: m
            for m in find(ModuleKind.PREPROCESSING, task.family, Modality(task.modality))
            if m.declares().name in PREPROCESSING_CHAIN
        }
        self.modules = {**self.methods, **self.preprocessors}

    # -- candidate sampling ------------------------------------------------

    def _sample_spec(self, method_name: str) -> PipelineSpec:
        pre = []
        for name in PREPROCESSING_CHAIN:
            module = self.preprocessors.get(name)
            if module is None:
                continue
            pre.append({
                "name": name, "version": module.declares().version,
                "config": sample_config(module.space(), self.rng),
            })
        method = self.methods[method_name]
        return PipelineSpec(
            preprocessing=pre,
            method={
                "name": method_name, "version": method.declares().version,
                "config": sample_config(method.space(), self.rng),
            },
        )

    def _fidelity_ladder(self, method_name: str) -> tuple[float, ...]:
        levels = self.methods[method_name].hints().fidelity_levels
        return tuple(levels) or (1.0,)

    def _next_methods(self, k: int) -> list[str]:
        """Next `k` methods, round-robin across batches so every method gets a
        turn before any gets a second one. The first pass keeps registration
        order (the staple methods lead a short run); later passes shuffle."""
        out: list[str] = []
        while len(out) < k:
            if not self._queue:
                self._queue = list(self.methods)
                if not self._first_cycle:
                    self.rng.shuffle(self._queue)
                self._first_cycle = False
                self._queue.reverse()  # pop() from the end = front of the order
            out.append(self._queue.pop())
        return out

    def _trial_cap(self, fidelity: float) -> float | None:
        """Seconds a trial may run before it is interrupted, or None for no
        cap. Uncapped until the run has a usable result, and for the one
        full-fidelity fit finalize will reuse — a run must end with a model."""
        if not any(t.status == "ok" for t in self.archive):
            return None
        if fidelity >= 1.0 and not self._fitted_full:
            return None
        return max(self.budget.wall_clock_s - self.budget.elapsed, MIN_TRIAL_CAP_S)

    # -- trial execution ----------------------------------------------------

    def _run_trial(self, spec: PipelineSpec, fidelity: float) -> Trial:
        trial = Trial(id=self._next_id, spec=spec, fidelity=fidelity, seed=1000 + self._next_id)
        self._next_id += 1
        started = time.monotonic()
        try:
            with _deadline(self._trial_cap(fidelity)):
                result, fitted = self.evaluator.evaluate_spec(
                    spec, self.modules, self.train, fidelity, trial.seed)
            trial.score, trial.metrics, trial.cost_s = result.score, result.metrics, result.cost_s
            key = (spec.method["name"], fidelity)
            mean, n = self._cost.get(key, (0.0, 0))
            self._cost[key] = ((mean * n + trial.cost_s) / (n + 1), n + 1)
            if fidelity >= 1.0 and fitted is not None:  # finalize reuses, no refit
                self._fitted_full[spec.key()] = (trial.score, fitted)
                if len(self._fitted_full) > 5:
                    worst = min(self._fitted_full, key=lambda k: self._fitted_full[k][0])
                    del self._fitted_full[worst]
        except Exception:
            trial.status = "error"
            trial.error = traceback.format_exc(limit=3)
            trial.cost_s = time.monotonic() - started
        self.archive.append(trial)
        self.budget.trials_done += 1
        if self.on_trial is not None:
            self.on_trial(trial)
        return trial

    # -- main loop -----------------------------------------------------------

    def run(self, progress: Callable[[str], None] = lambda s: None) -> list[Trial]:
        rung_fidelities = self._fidelity_ladder(next(iter(self.methods)))
        all_error_batches = 0
        while not self.budget.search_exhausted():
            specs = [self._sample_spec(name) for name in self._next_methods(self.batch_size)]
            if self._warm:  # warm-starts lead the first batch(es)
                known = {m for m in self.methods}
                usable = [s for s in self._warm if s.method["name"] in known]
                specs = (usable + specs)[: max(self.batch_size, len(usable))]
                self._warm = []
            survivors = specs
            batch_admitted = 0
            batch_ok = 0
            for rung, fidelity in enumerate(rung_fidelities):
                results = []
                for spec in survivors:
                    if self.budget.search_exhausted():
                        break
                    if not self._affordable(spec.method["name"], fidelity):
                        continue  # admission control: don't start what can't finish
                    results.append(self._run_trial(spec, fidelity))
                batch_admitted += len(results)
                ok = sorted(
                    (t for t in results if t.status == "ok"), key=lambda t: t.score, reverse=True
                )
                batch_ok += len(ok)
                est = self.budget.estimate()
                failure = "" if ok else self._rung_error(results)
                best_desc = ""
                if ok:  # name the winning algorithm + its params for this rung
                    b = ok[0]
                    shown = metric_value(self.task.primary_metric, b.score)
                    best_desc = (f", best {self.task.primary_metric}={shown:.4f}"
                                 f" {b.spec.method['name']}"
                                 f"({_compact_config(b.spec.method['config'])})")
                progress(
                    f"rung f={fidelity:g}: {len(ok)}/{len(results)} ok"
                    + best_desc
                    + (f" — {failure}" if failure else "")
                    + f"  [{est['elapsed_s']:.0f}s elapsed, ~{est['estimated_end_in_s']:.0f}s left]"
                )
                if rung == len(rung_fidelities) - 1 or not ok:
                    break
                survivors = [t.spec for t in ok[: max(1, len(ok) // REDUCTION)]]
            if batch_admitted == 0:  # nothing affordable anymore: stop, don't spin
                break
            if batch_ok == 0:  # every admitted trial errored
                all_error_batches += 1
                if all_error_batches >= MAX_ALL_ERROR_BATCHES:
                    sig, count, total = self.error_summary()
                    progress(f"stopping search: {all_error_batches} consecutive batches "
                             f"with every trial failing ({total} errors; "
                             f"most common ×{count}: {sig})")
                    break
            else:
                all_error_batches = 0
        return self.archive

    @staticmethod
    def _rung_error(results: list[Trial]) -> str:
        errors = [t.error.strip().splitlines()[-1] for t in results
                  if t.status == "error" and t.error]
        return errors[0] if errors else ""

    def method_leaderboard(self) -> list[dict[str, Any]]:
        """Per-method view of the whole search: for every method admitted to the
        search, its best validation score and trial counts, or — when it produced
        no usable trial — the reason (all trials errored, or the budget never
        reached it). Every searched method appears exactly once, so a caller can
        show the complete field with nothing silently dropped.
        """
        order = {"scored": 0, "failed": 1, "not-sampled": 2}
        rows: list[dict[str, Any]] = []
        for name in self.methods:
            trials = [t for t in self.archive if t.spec.method["name"] == name]
            ok = [t for t in trials if t.status == "ok" and t.score is not None]
            errored = [t for t in trials if t.status == "error"]
            if ok:
                # Judge each method on the most data it actually reached: the best
                # score among its highest-fidelity trials. Fair across methods (no
                # method flattered by a lucky small-sample rung) and the reported
                # per-metric stats are the least optimistic ones available for it.
                max_fid = max(t.fidelity for t in ok)
                best = max((t for t in ok if t.fidelity == max_fid), key=lambda t: t.score)
                rows.append({
                    "method": name, "status": "scored",
                    # scores are stored oriented (higher=better); best_score is
                    # the metric's own value, score_oriented what ranking uses.
                    "best_score": metric_value(self.task.primary_metric, best.score),
                    "score_oriented": best.score, "best_fidelity": max_fid,
                    # full metric dict + winning config so a caller can compare
                    # methods on f1/accuracy/etc. and see how to reproduce each.
                    "metrics": {k: round(v, 4) for k, v in best.metrics.items()},
                    "config": dict(best.spec.method["config"]),
                    "trials": len(trials), "ok": len(ok), "errors": len(errored),
                    "reason": "",
                })
            elif errored:
                sigs: dict[str, int] = {}
                for t in errored:
                    if t.error:
                        line = t.error.strip().splitlines()[-1]
                        sigs[line] = sigs.get(line, 0) + 1
                reason = max(sigs, key=sigs.get) if sigs else "all trials failed"
                rows.append({
                    "method": name, "status": "failed",
                    "best_score": None, "best_fidelity": None,
                    "trials": len(trials), "ok": 0, "errors": len(errored),
                    "reason": reason,
                })
            else:
                rows.append({
                    "method": name, "status": "not-sampled",
                    "best_score": None, "best_fidelity": None,
                    "trials": 0, "ok": 0, "errors": 0,
                    "reason": "not reached within the time/trial budget",
                })
        # best first by ORIENTED score (so the lowest rmse leads, not the highest)
        rows.sort(key=lambda r: (order[r["status"]], -r.get("score_oriented", 0.0)))
        return rows

    def error_summary(self) -> tuple[str, int, int]:
        """(most common error signature, its count, total errored trials)."""
        sigs: dict[str, int] = {}
        for t in self.archive:
            if t.status == "error" and t.error:
                sig = t.error.strip().splitlines()[-1]
                sigs[sig] = sigs.get(sig, 0) + 1
        if not sigs:
            return "", 0, 0
        top = max(sigs.items(), key=lambda kv: kv[1])
        return top[0], top[1], sum(sigs.values())

    def _affordable(self, method_name: str, fidelity: float) -> bool:
        """Estimated trial cost must fit the remaining search window.
        Unknown costs are admitted (extrapolated from lower fidelity when
        available) — the estimate improves as the archive grows."""
        if fidelity >= 1.0 and not self._fitted_full:
            return True  # always invest in one full-fidelity fit: finalize reuses it
        remaining = self.budget.search_deadline_s - self.budget.elapsed
        est = self.trial_cost_estimate(method_name, fidelity)
        return est is None or est <= remaining

    def trial_cost_estimate(self, method_name: str, fidelity: float) -> float | None:
        """Mean observed cost at this fidelity, else extrapolated from lower
        rungs as cost ~ fidelity ** e. `e` is the larger of the method's
        declared exponent and the one observed between its two highest known
        rungs (clamped to [1, 3]) — a linear guess under-prices kernel methods
        several-fold and lets one trial eat the budget."""
        est = self._cost.get((method_name, fidelity))
        if est:
            return est[0]
        lower = sorted((f, m) for (n, f), (m, _) in self._cost.items()
                       if n == method_name and f < fidelity)
        if not lower:
            return None
        module = self.methods.get(method_name)
        exponent = module.hints().cost_exponent if module is not None else 1.0
        if len(lower) >= 2:
            (f0, m0), (f1, m1) = lower[-2], lower[-1]
            if m0 > 0 and m1 > 0:
                exponent = max(exponent, math.log(m1 / m0) / math.log(f1 / f0))
        exponent = min(max(exponent, 1.0), 3.0)
        f, m = lower[-1]
        return m * (fidelity / f) ** exponent

    def get_fitted(self, spec_key: str):
        entry = self._fitted_full.get(spec_key)
        return entry[1] if entry else None

    def best_trials(self, k: int) -> list[Trial]:
        """Top-k distinct pipelines by score, preferring higher-fidelity
        evidence; lower-fidelity survivors fill remaining slots (they are
        re-validated at full fidelity during finalize)."""
        seen: set[str] = set()
        out = []
        for t in sorted(
            (t for t in self.archive if t.status == "ok"),
            key=lambda t: (t.fidelity, t.score), reverse=True,
        ):
            if t.spec.key() in seen:
                continue
            seen.add(t.spec.key())
            out.append(t)
        out.sort(key=lambda t: t.score, reverse=True)
        return out[:k]
