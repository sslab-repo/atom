"""End-to-end run driver: ADP -> fingerprint -> task spec (confirm gate) ->
budgeted search -> refit + greedy ensemble -> LOCKED test evaluation ->
provenance. The CLI is a thin wrapper around run_package()."""

from __future__ import annotations

import difflib
import time
from collections.abc import Callable
from dataclasses import dataclass

from atom.contract import TaskFamily
from atom.core.dataset import load_matrix
from atom.core.ensemble import greedy_ensemble
from atom.core.evaluation import Evaluator
from atom.core.ingest import Fingerprint, fingerprint
from atom.core.orchestrator import Budget, Orchestrator, fit_pipeline
from atom.core.provenance import RunWriter
from atom.core.task_inference import TaskSpec, infer
from atom.data import ChecksumMismatch, DatasetPackage
from atom.errors import AtomError
from atom.registries.builtins import load_builtins
from atom.registries.metrics.basic import metric_value

RUNNABLE_FAMILIES = {
    TaskFamily.CLASSIFICATION, TaskFamily.REGRESSION,
    TaskFamily.CLUSTERING, TaskFamily.ANOMALY_DETECTION,
}
SUPERVISED = {TaskFamily.CLASSIFICATION, TaskFamily.REGRESSION}
TOP_K = 5


@dataclass
class RunOutcome:
    run_dir: str
    task: TaskSpec
    final_kind: str  # "single" | "ensemble"
    val_score: float
    test_metrics: dict[str, float]
    n_trials: int
    elapsed_s: float


def run_package(
    package_path: str,
    target: str | None = None,
    wall_clock_s: float = 120.0,
    max_trials: int | None = None,
    min_trials: int | None = None,
    max_rows: int = 100_000,
    out_root: str = "runs",
    kb_root: str | None = None,  # default: $ATOM_HOME/metakb or ~/.atom/metakb
    force_task: str | None = None,  # task-family override (confirm gate)
    include_experimental: bool = False,
    only_methods: set[str] | None = None,  # --methods: restrict the search
    seed: int = 0,
    confirm: Callable[[TaskSpec, Fingerprint], bool] = lambda spec, fp: True,
    progress: Callable[[str], None] = lambda s: None,
    kb_read_roots: list[str] | None = None,  # extra read-only meta-KBs (warm-start only)
    verify: bool = True,  # check processed splits against the manifest checksums
) -> RunOutcome:
    """Run ATOM on one dataset package. Raises `AtomError` when the run cannot
    proceed for a reason the caller can act on (it never calls sys.exit)."""
    load_builtins()
    if include_experimental:  # external drop-ins register via entry points
        from atom.registries import discover

        n_ext = discover()
        if n_ext:
            progress(f"discovered {n_ext} external module(s) via entry points (experimental)")
    started = time.monotonic()

    with DatasetPackage.open(package_path) as pkg:
        if verify:
            _verify_package(pkg, progress)
        fp = fingerprint(pkg)
        task = infer(fp, target_override=target, task_override=force_task)
        # everything that can fail does so BEFORE the gate
        _preflight(pkg, fp, task, only_methods, include_experimental)
        if not confirm(task, fp):  # the confirm gate (ADR: before spending budget)
            raise AtomError("aborted at confirm gate")

        from atom.core.device import describe as _device_describe
        progress(_device_describe())  # cpu / cuda / mps (deep tier presence)

        # Provenance opens before any budget is spent: a run that fails or is
        # killed still leaves run.json (status) + the trials finished so far.
        writer = RunWriter(out_root, pkg.source.name)
        try:
            writer.write_run({
                "package": {"id": pkg.manifest.content_id, "name": pkg.manifest.name,
                            "path": str(package_path)},
                "task": task.to_dict(),
                "budget": {"wall_clock_s": wall_clock_s, "max_trials": max_trials,
                           "min_trials": min_trials},
                "seed": seed,
            }, status="running")
            if task.family is TaskFamily.ANOMALY_DETECTION:
                outcome = _run_anomaly(pkg, fp, task, max_rows, include_experimental,
                                       seed, progress, started, writer)
            else:
                outcome = _run_search(
                    pkg, fp, task, writer, package_path=package_path,
                    wall_clock_s=wall_clock_s, max_trials=max_trials, min_trials=min_trials,
                    max_rows=max_rows, kb_root=kb_root, kb_read_roots=kb_read_roots,
                    include_experimental=include_experimental, only_methods=only_methods,
                    seed=seed, progress=progress, started=started)
            writer.write_status("complete")
            return outcome
        except BaseException as exc:  # incl. KeyboardInterrupt: record, then re-raise
            writer.write_status("failed", error=f"{type(exc).__name__}: {exc}"[:2000])
            raise
        finally:
            writer.close()


def _verify_package(pkg, progress) -> None:
    """Lazy integrity (ADR-0003) made real: hash the processed splits a run is
    about to read and compare with the manifest."""
    try:
        checked = pkg.verify_processed()
    except ChecksumMismatch as exc:
        raise AtomError(
            f"package integrity check failed — {exc}. The file differs from what the "
            "manifest recorded: re-pack the dataset, or pass --no-verify to run anyway."
        ) from exc
    if checked:
        progress(f"verified {len(checked)} processed file(s) against the manifest checksums")


def _preflight(pkg, fp, task, only_methods=None, include_experimental=False) -> None:
    """Refuse, with a reason, anything this run cannot do — before the confirm
    gate, so nobody confirms a task that is about to be rejected."""
    if task.family not in RUNNABLE_FAMILIES:
        raise AtomError(
            f"task inferred as {task.family.value}"
            + (f"/{task.setting.value}" if task.setting else "")
            + " — no stable modules for this family yet. "
            "For supervised data pass --target <column>."
        )
    if pkg.manifest.mode != "tabular":
        raise AtomError(
            f"modality '{fp.modality}' (mode={pkg.manifest.mode}): data plane is "
            "ready (pack/inspect work) but method modules for this modality land "
            "with the foundation adapters — deferred, see docs/status.md."
        )
    # Declared non-tabular CSV modality (ADR-0008): the handler lands in its
    # phase; until then say so plainly instead of dropping to a generic error.
    if fp.modality in ("text", "timeseries"):
        raise AtomError(
            f"modality '{fp.modality}' declared (--type): its methods are not "
            "installed yet (ADR-0008 phased rollout). Re-pack with --type tabular "
            "to run it as plain tabular data, or install the deep tier when available."
        )
    if task.family in SUPERVISED:
        if not task.target:
            raise AtomError(
                f"{task.family.value} needs a labeled target, and this package declares "
                "none — pass --target <column> (or --task clustering / anomaly-detection "
                "for unlabeled data).")
        known = [c.name for c in fp.columns]
        if known and task.target not in known:
            by_folded = {k.strip().lower(): k for k in known}  # 'Y' vs 'y', padding
            folded = task.target.strip().lower()
            close = ([by_folded[folded]] if folded in by_folded else
                     [by_folded[k] for k in difflib.get_close_matches(
                         folded, list(by_folded), n=1, cutoff=0.6)])
            hint = f" — did you mean {close[0]!r}?" if close else ""
            raise AtomError(
                f"target column {task.target!r} is not in this package{hint}\n"
                f"columns: {', '.join(known[:25])}")
    if only_methods and task.family is not TaskFamily.ANOMALY_DETECTION:
        from atom.contract import Modality, ModuleKind
        from atom.registries import find

        available = {m.declares().name for m in find(
            ModuleKind.METHOD, task.family, Modality(task.modality),
            include_experimental=include_experimental)}
        unknown = set(only_methods) - available
        if unknown:
            raise AtomError(
                f"--methods: unknown {sorted(unknown)} for {task.family.value}; "
                f"available: {', '.join(sorted(available))}")


def _resolve_classes(task, train, val, progress) -> None:
    """Settle class count, imbalance and the primary metric from the labels
    actually loaded. The fingerprint only SAMPLES train (and a --target
    override is not profiled at all), so its class count is a guess; a wrong
    guess picks roc_auc for a 3-class problem."""
    import numpy as np

    if train.n == 0:
        raise AtomError(f"the training split has no rows labeled with '{task.target}'")
    labels, counts = np.unique(train.y.astype(str), return_counts=True)
    if len(labels) < 2:
        raise AtomError(
            f"target '{task.target}' has a single class ({labels[0]!r}) in the training "
            "split — there is nothing to classify.")
    val_labels = set(np.unique(val.y.astype(str)).tolist()) if val.y is not None else set()
    observed = len(set(labels.tolist()) | val_labels)
    profiled = task.n_classes
    if profiled != observed:
        task.n_classes = observed
        task.imbalanced = bool(counts.min() / counts.max() < 0.01)
        task.primary_metric = "roc_auc" if observed == 2 else "f1_macro"
        if task.imbalanced and not any("severe class imbalance" in n for n in task.notes):
            task.notes.append("severe class imbalance (observed at load)")
        if profiled is None:
            progress(f"resolved target: {task.n_classes} classes, "
                     f"metric={task.primary_metric}"
                     + (", imbalanced" if task.imbalanced else ""))
        else:
            note = (f"class count corrected at load: the profile sampled {profiled}, "
                    f"the data has {observed} (metric={task.primary_metric})")
            task.notes.append(note)
            progress(note)
    if task.primary_metric == "roc_auc" and len(val_labels) < 2:
        task.primary_metric = "f1_macro"
        note = ("validation split holds a single class, so roc_auc is undefined there: "
                "selecting on f1_macro (re-pack with a larger val share for a reliable estimate)")
        task.notes.append(note)
        progress(f"WARNING {note}")


def _run_search(pkg, fp, task, writer, *, package_path, wall_clock_s, max_trials, min_trials,
                max_rows, kb_root, kb_read_roots, include_experimental, only_methods,
                seed, progress, started) -> RunOutcome:
    """Supervised + clustering path: budgeted search -> finalize -> ensemble ->
    locked test -> export."""
    budget = Budget(wall_clock_s=wall_clock_s, max_trials=max_trials, min_trials=min_trials)
    phases: dict[str, float] = {}
    progress(f"loading train/val (max {max_rows:,} train rows)…")
    train = load_matrix(pkg, fp, "train", task.target, max_rows=max_rows, seed=seed)
    val = load_matrix(pkg, fp, "val", task.target, max_rows=max(max_rows // 2, 10_000),
                      seed=seed + 1)
    # raw-sequence packages carry a (channels, length) shape so the deep
    # sequence models (conv1d/lstm) can reshape the flat feature matrix.
    _src = pkg.manifest.dataset_source
    if _src.get("layout") == "raw" and _src.get("n_channels") and _src.get("seq_len"):
        shape = (int(_src["n_channels"]), int(_src["seq_len"]))
        train.seq_shape = val.seq_shape = shape
        progress(f"raw sequences: {shape[0]} channels x {shape[1]} steps")
    phases["load_s"] = round(budget.elapsed, 1)
    if train.dropped:
        progress(f"dropped {len(train.dropped)} non-feature columns "
                 f"({', '.join(list(train.dropped)[:6])}…)")
    if train.unlabeled_dropped or val.unlabeled_dropped:
        progress(f"dropped unlabeled rows (missing '{task.target}'): "
                 f"{train.unlabeled_dropped} train, {val.unlabeled_dropped} val")
    if not train.features:
        raise AtomError(
            "no usable features — every column was dropped "
            f"({', '.join(f'{k}: {v}' for k, v in list(train.dropped.items())[:5])}…). "
            "Text/high-cardinality data needs the M6 foundation modules.")

    leaks = _leak_screen(train, task)
    for warning in leaks:
        task.notes.append(warning)
        progress(f"WARNING {warning}")

    if task.family is TaskFamily.CLASSIFICATION and train.y is not None:
        _resolve_classes(task, train, val, progress)

    # Meta-KB flywheel (M4): nearest-fingerprint winners warm-start the search.
    from atom.core.orchestrator.pipeline import PipelineSpec
    from atom.metakb import MetaKB, summarize_for_kb

    kb = MetaKB(kb_root, read_roots=kb_read_roots)
    summary = summarize_for_kb(fp, task)
    neighbors = kb.nearest(summary)
    warm_specs = [PipelineSpec(**n["best_pipeline"]) for n in neighbors]
    if neighbors:
        prior_metric = neighbors[0].get("metric") or "score"
        # a prior score only means something on the same metric AND a
        # scale-free one — a prior rmse lives on another target's scale
        scale_free = {"roc_auc", "f1_macro", "accuracy", "balanced_accuracy",
                      "r2", "silhouette"}
        prior_value = metric_value(prior_metric, neighbors[0]["val_score"])
        prior = (f"best prior {prior_metric}≈{prior_value:.3f}, "
                 if prior_metric == task.primary_metric
                 and prior_metric in scale_free else "")
        progress(f"meta-KB: warm-starting from {len(neighbors)} similar run(s), "
                 f"{prior}cost≈{neighbors[0]['cost_s']:.0f}s")

    cv_folds = 3 if val.n < 1000 else 0  # small-data mode (locked default)
    if cv_folds:
        progress(f"small-data mode: {cv_folds}-fold CV scoring "
                 f"(val split has only {val.n} rows)")
        task.notes.append(f"small-data: {cv_folds}-fold CV used for trial scoring")
    evaluator = Evaluator(task, val, cv_folds=cv_folds)
    orch = Orchestrator(task, train, evaluator, budget, seed=seed, warm_specs=warm_specs,
                include_experimental=include_experimental, only_methods=only_methods,
                on_trial=lambda t: writer.append_trial(t.to_dict()))  # live trials.jsonl
    progress(f"searching: {len(orch.methods)} methods × preprocessing, "
             f"budget {wall_clock_s:.0f}s" + (f" / {max_trials} trials" if max_trials else ""))
    orch.run(progress=progress)
    phases["search_s"] = round(budget.elapsed - phases["load_s"], 1)

    # Finalize the full top-K at full fidelity. A broad, diverse pool is
    # what lets deployability-aware selection (below) fall back to a
    # parity-faithful model when the top scorer's fused graph drifts —
    # so we keep all TOP_K, not a budget-shrunk 2. Reused search-time fits
    # are free; fresh refits get a generous ceiling (the tail is soft).
    top = orch.best_trials(TOP_K)
    if not top:
        sig, count, total = orch.error_summary()
        if total:  # failures, not slowness: say what actually broke
            raise AtomError(
                f"no successful trials: {total} trial(s) failed — "
                f"most common error (×{count}): {sig}")
        raise AtomError("no successful trials within budget — increase --time-budget")
    progress(f"finalizing: up to {len(top)} candidates at full fidelity…")
    candidates, outputs, kept = [], [], []
    for t in top:
        # Finalize the whole pool: a diverse full-fidelity set is what feeds
        # selection + ensembling, and search overrun must not starve it.
        # Compute is not the constraint; only a generous anti-hang ceiling
        # (3x budget) guards a pathologically slow refit once we already
        # have a usable candidate.
        reused = orch.get_fitted(t.spec.key())
        est = orch.trial_cost_estimate(t.spec.method["name"], 1.0)
        runaway = (reused is None and candidates
                   and est is not None
                   and budget.elapsed + est > wall_clock_s * 3.0)
        if runaway:
            progress(f"skipping finalist {t.spec.method['name']}: its full refit "
                     f"(~{est:.0f}s) would pass 3x the time budget")
            continue
        try:
            fitted = reused or fit_pipeline(t.spec, orch.modules, train, 1.0, seed=t.seed)
            candidates.append(fitted)
            outputs.append(fitted.predict(val.X))
            kept.append(t)  # stays index-aligned with candidates/outputs
        except Exception as exc:  # a candidate failing must not kill the run
            progress(f"candidate failed at full fidelity, skipping: {exc}")
    if not candidates:
        raise AtomError("all finalize candidates failed at full fidelity — the search "
                        f"trials are in {writer.dir / 'provenance' / 'trials.jsonl'}")
    singles = [evaluator.oriented(evaluator.score_predictions(
                   val.y, o, X=evaluator.metric_features(c, val.X)))
               for c, o in zip(candidates, outputs)]
    best_single_idx = max(range(len(singles)), key=singles.__getitem__)

    if task.family in SUPERVISED and budget.elapsed < wall_clock_s:
        ensemble, ens_score = greedy_ensemble(evaluator, outputs, val.y)
        use_ensemble = (ens_score > singles[best_single_idx]
                        and len(set(ensemble.members)) > 1)
    else:  # clustering (labels not comparable) or budget spent: best single
        ensemble, use_ensemble = None, False
    phases["finalize_s"] = round(budget.elapsed - phases["load_s"] - phases["search_s"], 1)

    # LOCKED test set: read once, here, for the final report only.
    test = load_matrix(pkg, fp, "test", task.target, max_rows=max(max_rows // 2, 10_000),
                       seed=seed + 2)
    test_outputs = [c.predict(test.X) for c in candidates]
    from atom.core.ensemble.greedy import _global_proba
    from atom.core.provenance.amp import export_amp

    parity_X, parity_y = _parity_sample(val, task)

    def _combine_test():  # ensemble prediction on the locked test set
        for o in test_outputs:
            o["_proba_global"] = (_global_proba(o, ensemble.classes)
                                  if ensemble.classes is not None else None)
        return ensemble.combine(test_outputs)

    # Deployment options ranked by val score. Deployability-aware selection,
    # performance-first: ship the best-scoring candidate; only fall back to a
    # parity-faithful one when it is within a small margin of the best
    # (deployability is a tie-break, never a reason to give up real score —
    # a model that scores 0.45 native / 0.44 ONNX still beats a faithful 0.30).
    # Compute is free, so we try candidates in score order.
    options = []
    if use_ensemble:
        options.append(("ensemble", None, ens_score))
    options += [("single", i, singles[i]) for i in range(len(candidates))]
    options.sort(key=lambda o: o[2], reverse=True)
    best_score = options[0][2]
    deploy_margin = 0.02 * max(abs(best_score), 1e-9)  # scale-free 2% band

    def _export(kind, idx):
        if kind == "ensemble":
            cand, members = candidates, ensemble.members
            classes = ensemble.classes
        else:
            cand, members = [candidates[idx]], None
            classes = [str(c) for c in (test_outputs[idx].get("classes") or [])] or None
        return export_amp(
            run_dir=writer.dir, task=task.to_dict(), candidates=cand,
            ensemble_members=members, classes=classes, features=train.features,
            sample_X=parity_X, sample_y=parity_y,
            lineage={"dataset_id": pkg.manifest.content_id,
                     "dataset_name": pkg.manifest.name,
                     "split": pkg.manifest.split.get("file"),
                     "atom_run": writer.dir.name},
            is_classifier=task.family is not TaskFamily.REGRESSION,
            should_stop=lambda: budget.elapsed > wall_clock_s * 1.5)

    chosen, amp, on_disk = None, None, None
    for kind, idx, score in options:
        if best_score - score > deploy_margin:
            break  # below the margin: no longer worth trading score for parity
        amp, on_disk = _export(kind, idx), (kind, idx)
        if amp["deployable"]:
            chosen = (kind, idx, score)
            break
    if chosen is None:  # nothing near-best is faithful: ship the best (native-only ok)
        chosen = options[0]
        if on_disk != chosen[:2]:  # model/ holds a later option: re-export the best
            amp = _export(chosen[0], chosen[1])
    final_kind, best_idx, val_score = chosen
    use_ensemble = final_kind == "ensemble"
    if not use_ensemble:
        best_single_idx = best_idx

    # Full-field report: every searched method with its best validation score
    # (or skip reason), flagged if it feeds the final model. Computed here so
    # it lands in both the terminal summary and metrics.json.
    final_methods = ({kept[i].spec.method["name"] for i in set(ensemble.members)}
                     if use_ensemble else {kept[best_single_idx].spec.method["name"]})
    # Best full-fidelity HELD-OUT val score per finalized method — the number
    # selection actually used. The leaderboard ranks by (CV) search score, so
    # surfacing this reconciles it with the * (blend membership): a method can
    # top the search leaderboard yet be re-scored lower at full fidelity.
    final_val_by_method: dict[str, float] = {}
    for _t, _s in zip(kept, singles):
        _nm = _t.spec.method["name"]
        final_val_by_method[_nm] = max(final_val_by_method.get(_nm, float("-inf")), _s)
    leaderboard = orch.method_leaderboard()
    for _r in leaderboard:
        _r["in_final"] = _r["method"] in final_methods
        _fv = final_val_by_method.get(_r["method"])
        _r["final_val"] = (metric_value(task.primary_metric, _fv)
                           if _fv is not None else None)  # None = not finalized

    if use_ensemble:
        final_test = _combine_test()
    else:
        final_test = test_outputs[best_single_idx]
    test_metrics = evaluator.score_predictions(
        test.y, final_test,
        X=evaluator.metric_features(
            None if use_ensemble else candidates[best_single_idx], test.X))

    # Binary classification ships probabilities; the default 0.5 cut can
    # be degenerate on imbalanced data (stroke: auc 0.90, bal_acc 0.50).
    # Tune AND accept the threshold on VAL, then report test metrics at it
    # whatever they turn out to be (report-only: the AMP's proba output is
    # what deployers threshold).
    if task.family is TaskFamily.CLASSIFICATION and task.n_classes == 2:
        val_final = (ensemble.combine(outputs) if use_ensemble
                     else outputs[best_single_idx])
        _tuned_threshold(val.y, val_final, test.y, final_test,
                         test_metrics, progress)

    suspicions = [n for n in task.notes if n.startswith(
        ("possible-target-leakage", "possible-conditional-leakage",
         "suspicious-correlation"))]
    near_perfect = any(test_metrics.get(k, 0.0) >= thr for k, thr in
                       (("r2", 0.995), ("roc_auc", 0.999), ("accuracy", 0.999)))
    if suspicions and near_perfect:
        verdict = ("suspiciously-perfect: near-perfect test score after "
                   f"{len(suspicions)} correlated-feature warning(s) — verify those "
                   "features aren't derived from the target")
        task.notes.append(verdict)
        progress(f"WARNING {verdict}")

    writer.write_run({
        "package": {"id": pkg.manifest.content_id, "name": pkg.manifest.name,
                    "path": str(package_path)},
        "task": task.to_dict(),
        "budget": {"wall_clock_s": wall_clock_s, "max_trials": max_trials,
                   "min_trials": min_trials},
        "data": {"train_rows": train.n, "val_rows": val.n, "test_rows": test.n,
                 "features": len(train.features), "dropped": train.dropped},
        "phases": phases,
        "leak_warnings": leaks,
        "seed": seed,
    }, status="running")  # run_package marks it complete once everything is written
    writer.write_metrics({
        "primary_metric": task.primary_metric,
        "final": final_kind,
        "val_score": metric_value(task.primary_metric, val_score),
        "val_score_oriented": val_score,
        "test": test_metrics,
        "candidates": [
            {"pipeline": t.spec.to_dict(), "val_score_oriented": s}
            for t, s in zip(kept, singles)
        ],
        "leaderboard": leaderboard,
        "ensemble_members": ensemble.members if use_ensemble else None,
    })
    writer.write_model({
        "task": task.to_dict(),
        "kind": final_kind,
        "pipelines": [c for c in (candidates if use_ensemble else
                                  [candidates[best_single_idx]])],
        "ensemble": ensemble if use_ensemble else None,
        "features": train.features,
    })
    phases["export_s"] = round(budget.elapsed - sum(phases.values()), 1)
    progress("phases: " + "  ".join(f"{k}={v}s" for k, v in phases.items()))
    progress(f"AMP: deployable={amp['deployable']} "
             f"({len(amp['graphs'])} ONNX graph(s), parity "
             f"{'ok' if all(p.get('pass') for p in amp['parity']) else 'FAILED'}"
             f", selected {final_kind})")
    _print_leaderboard(leaderboard, task.primary_metric, progress)

    # Store the flywheel record: fingerprint summary -> winning config.
    best_spec = (kept[best_single_idx].spec if not use_ensemble
                 else kept[max(set(ensemble.members), key=ensemble.members.count)].spec)
    kb.append(summary, pkg.manifest.content_id, best_spec.to_dict(),
              val_score, test_metrics, budget.elapsed, metric=task.primary_metric)

    return RunOutcome(
        run_dir=str(writer.dir), task=task, final_kind=final_kind, val_score=val_score,
        test_metrics=test_metrics, n_trials=len(orch.archive),
        elapsed_s=time.monotonic() - started,
    )


_METRIC_ABBR = {"balanced_accuracy": "bal_acc", "accuracy": "acc",
                "f1_macro": "f1_macro", "roc_auc": "roc_auc",
                "r2": "r2", "rmse": "rmse", "mae": "mae"}


def _print_leaderboard(rows, metric, progress) -> None:
    """Print every searched method with the full validation-metric line at its
    best trial (primary metric first, then accuracy / f1 / etc.), or the reason
    it produced no result. Locked test is scored once on the final model only, so
    these are validation numbers — stated in the header and footer."""
    scored = [r for r in rows if r["status"] == "scored"]
    skipped = [r for r in rows if r["status"] != "scored"]
    progress(f"=== all {len(rows)} methods searched — validation metrics at each "
             f"method's best trial (sorted by {metric}; * = in the final model) ===")
    name_w = max((len(r["method"]) for r in rows), default=8)
    # Stable column set (primary metric first, then any others seen) so every row
    # lines up even when a method lacks a metric — e.g. perceptron has no roc_auc.
    cols = [metric]
    for r in scored:
        for k in (r.get("metrics") or {}):
            if k not in cols:
                cols.append(k)
    for r in scored:
        star = "*" if r.get("in_final") else " "
        m = r.get("metrics") or {}
        cells = []
        for k in cols:
            label = _METRIC_ABBR.get(k, k)
            cells.append(f"{label}={m[k]:.4f}" if k in m else " " * (len(label) + 7))
        fid = r.get("best_fidelity")
        # only flag fidelity when a method never reached full data — the caveat
        # that its numbers rest on a subsample; full-fidelity is the silent norm.
        partial = f" @f{fid:g}" if fid and fid < 1.0 else ""
        # finalists carry the held-out val score selection actually used; show it
        # so the CV-sorted leaderboard reconciles with the * (blend membership).
        final = (f"   -> final val {r['final_val']:.4f}"
                 if r.get("final_val") is not None else "")
        progress(f"  {star} {'  '.join(cells)}   {r['method']:<{name_w}s}  "
                 f"({r['ok']} trial(s){partial}){final}")
    for r in skipped:
        progress(f"    skipped  {r['method']:<{name_w}s} — {r['reason']}")
    progress("(sorted by cross-validated search score; '-> final val' = the "
             "finalist re-scored on the held-out val split after a full-data refit "
             "— the number selection used.)")
    progress("(* = chosen into the final model (greedy blend) by that held-out "
             "score, so it can rank differently from the leaderboard; the locked "
             "test set is scored once, on the final model only — see 'test' above.)")


def _parity_sample(val, task, cap: int = 1024, per_class_min: int = 50):
    """Parity sample for AMP export. Classification samples are STRATIFIED
    with a minority floor — on a 3%-positive dataset a flat 512-row sample
    held ~15 positives, making f1-delta pure noise."""
    import numpy as np

    if task.family not in SUPERVISED or val.y is None:
        return val.X[:cap], (val.y[:cap] if task.family in SUPERVISED else None)
    if task.family is TaskFamily.REGRESSION:
        return val.X[:cap], val.y[:cap]
    y = val.y.astype(str)
    idx_parts = []
    classes = np.unique(y)
    per_class = max(per_class_min, cap // max(len(classes), 1))
    if per_class * len(classes) > cap:  # many classes: shrink the floor rather than
        per_class = max(1, cap // len(classes))  # truncate whole classes off the end
    for cls in classes:
        cls_idx = np.flatnonzero(y == cls)
        idx_parts.append(cls_idx[:per_class])
    idx = np.sort(np.concatenate(idx_parts))
    return val.X[idx], val.y[idx]


def _tuned_threshold(val_y, val_out, test_y, test_out, test_metrics, progress) -> None:
    """Pick the balanced-accuracy-optimal proba cut on val and — if it beats the
    model's default labels ON VAL by a clear margin — report test metrics at it.
    The accept/reject decision never looks at test: whatever the test number
    turns out to be is reported, better or worse. Never touches the model."""
    import numpy as np

    proba_v, proba_t = val_out.get("proba"), test_out.get("proba")
    classes = val_out.get("classes")
    if proba_v is None or proba_t is None or classes is None or len(classes) != 2:
        return
    from sklearn.metrics import balanced_accuracy_score, f1_score

    pos = str(classes[1])
    pv = np.asarray(proba_v, dtype=float)[:, 1]
    pt = np.asarray(proba_t, dtype=float)[:, 1]
    yv = (np.asarray(val_y).astype(str) == pos).astype(int)
    yt = (np.asarray(test_y).astype(str) == pos).astype(int)
    if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
        return
    grid = np.unique(np.append(np.quantile(pv, np.linspace(0.01, 0.99, 99)), 0.5))
    thr = float(max(grid, key=lambda t: balanced_accuracy_score(yv, pv >= t)))
    val_default = float(balanced_accuracy_score(
        yv, (np.asarray(val_out["pred"]).astype(str) == pos).astype(int)))
    val_tuned = float(balanced_accuracy_score(yv, pv >= thr))
    if thr == 0.5 or val_tuned <= val_default + 0.01:
        return  # no clear gain on val: keep the default operating point
    ba = float(balanced_accuracy_score(yt, pt >= thr))
    base = test_metrics.get("balanced_accuracy", 0.0)
    test_metrics["decision_threshold"] = round(thr, 4)
    test_metrics["balanced_accuracy_tuned"] = ba
    test_metrics["f1_macro_tuned"] = float(
        f1_score(yt, (pt >= thr).astype(int), average="macro"))
    progress(f"decision threshold tuned on val: {thr:.3f} (val balanced_accuracy "
             f"{val_default:.3f} -> {val_tuned:.3f}) — test balanced_accuracy "
             f"{base:.3f} -> {ba:.3f} (report-only; the AMP outputs probabilities)")


def _leak_screen(train, task, max_sample: int = 20_000, r_threshold: float = 0.98) -> list[str]:
    """Cheap target-leakage screen: flag features almost perfectly correlated
    with the target (measured need: szeged-weather 'Apparent Temperature',
    bank-churn precomputed Naive_Bayes columns both trained to 1.000 silently)."""
    import numpy as np

    if train.y is None or train.n < 50:
        return []
    n = min(train.n, max_sample)
    if task.family is TaskFamily.REGRESSION:
        try:
            yv = train.y[:n].astype(float)
        except (TypeError, ValueError):
            return []
    else:
        classes = np.unique(train.y[:n].astype(str))
        if len(classes) != 2:
            return []
        yv = (train.y[:n].astype(str) == classes[-1]).astype(float)
    flags = []
    flagged: set[str] = set()
    for j, name in enumerate(train.features):
        xj = train.X[:n, j]
        mask = np.isfinite(xj)
        if mask.sum() < 50 or np.std(xj[mask]) == 0 or np.std(yv[mask]) == 0:
            continue
        r = abs(float(np.corrcoef(xj[mask], yv[mask])[0, 1]))
        if r >= r_threshold:
            flags.append(f"possible-target-leakage: '{name}' (|r|={r:.3f})")
            flagged.add(name)
        elif r >= 0.90:  # second tier: worth a human look, not a near-certain leak
            flags.append(f"suspicious-correlation: '{name}' (|r|={r:.3f})")

    # Conditional leak: a feature marginally uncorrelated with the target but
    # near-perfectly correlated with it *inside* a low-cardinality group — the
    # interaction the marginal screen structurally can't see (ds-salaries:
    # 'salary' reconstructs 'salary_in_usd' within each 'salary_currency').
    # One-hot columns (named "col=value") are the ready-made group indicators.
    groups = [(j, name.split("=", 1)[0]) for j, name in enumerate(train.features) if "=" in name]
    for j, name in enumerate(train.features):
        if "=" in name or name in flagged:
            continue
        xj = train.X[:n, j]
        best_r, best_col = 0.0, None
        for gj, gcol in groups:
            m = (train.X[:n, gj] == 1.0) & np.isfinite(xj)
            if m.sum() < 50 or np.std(xj[m]) == 0 or np.std(yv[m]) == 0:
                continue
            r = abs(float(np.corrcoef(xj[m], yv[m])[0, 1]))
            if r > best_r:
                best_r, best_col = r, gcol
        if best_r >= r_threshold:
            flags.append(
                f"possible-conditional-leakage: '{name}' within '{best_col}' (|r|={best_r:.3f})")
    return flags


def _run_anomaly(pkg, fp, task, max_rows, include_experimental, seed, progress,
                 started, writer) -> RunOutcome:
    """Anomaly path (unlabeled): no honest model selection is possible
    without labels, so this is a DESCRIPTIVE run — fit the default config of
    the first matching stable detector, report score distribution and
    flagged fractions per split, ship the fitted detector + provenance."""
    import numpy as np

    from atom.contract import Modality, ModuleKind
    from atom.core.orchestrator.pipeline import PipelineSpec
    from atom.registries import find

    detectors = [
        m for m in find(ModuleKind.METHOD, task.family, Modality(task.modality),
                        include_experimental=include_experimental)
        if m.declares().setting == task.setting
    ]
    if not detectors:
        raise AtomError(f"no {task.setting.value} detector modules registered")
    detector = detectors[0]
    decl = detector.declares()
    progress(f"anomaly ({task.setting.value}): {decl.name} with default config")

    train = load_matrix(pkg, fp, "train", None, max_rows=max_rows, seed=seed)
    modules = {decl.name: detector}
    pre = []
    for name in ("impute-simple", "scale"):
        for m in find(ModuleKind.PREPROCESSING, task.family, Modality(task.modality)):
            if m.declares().name == name:
                modules[name] = m
                pre.append({"name": name, "version": m.declares().version, "config": {}})
    defaults = {p.name: p.default for p in detector.space().parameters
                if p.default is not None}
    spec = PipelineSpec(preprocessing=pre,
                        method={"name": decl.name, "version": decl.version,
                                "config": defaults})
    fitted = fit_pipeline(spec, modules, train, 1.0, seed=seed)

    report: dict[str, dict] = {}
    for split in ("val", "test"):
        m = load_matrix(pkg, fp, split, None, max_rows=max(max_rows // 2, 10_000),
                        seed=seed + 1)
        out = fitted.predict(m.X)
        pred = np.asarray(out["pred"])
        entry = {"rows": len(pred),
                 "flagged_fraction": float(np.mean(pred == -1))}
        if out.get("score") is not None:
            s = np.asarray(out["score"], dtype=float)
            entry["score_percentiles"] = {
                q: float(np.percentile(s, int(q))) for q in ("1", "5", "50", "95", "99")}
        report[split] = entry
        progress(f"{split}: flagged {entry['flagged_fraction']:.2%} of {entry['rows']:,} rows")

    writer.write_run({
        "package": {"id": pkg.manifest.content_id, "name": pkg.manifest.name},
        "task": task.to_dict(),
        "pipeline": spec.to_dict(),
        "data": {"train_rows": train.n, "features": len(train.features),
                 "dropped": train.dropped},
        "seed": seed,
    }, status="running")
    test_metrics = {"flagged_fraction": report["test"]["flagged_fraction"]}
    writer.write_metrics({"primary_metric": "descriptive", "final": "anomaly-detector",
                          "report": report})
    writer.write_model({"task": task.to_dict(), "kind": "anomaly-detector",
                        "pipelines": [fitted], "ensemble": None,
                        "features": train.features})

    from atom.core.provenance.amp import ANOMALY_AGREEMENT_MIN, export_amp

    amp = export_amp(
        run_dir=writer.dir, task=task.to_dict(), candidates=[fitted],
        ensemble_members=None, classes=None, features=train.features,
        sample_X=train.X[:256],
        lineage={"dataset_id": pkg.manifest.content_id,
                 "dataset_name": pkg.manifest.name,
                 "split": pkg.manifest.split.get("file"),
                 "atom_run": writer.dir.name},
        is_classifier=True,  # discrete -1/1 labels: parity by agreement
        agreement_min=ANOMALY_AGREEMENT_MIN,
    )
    progress(f"AMP: deployable={amp['deployable']}")
    return RunOutcome(run_dir=str(writer.dir), task=task, final_kind="anomaly-detector",
                      val_score=float("nan"), test_metrics=test_metrics,
                      n_trials=1, elapsed_s=time.monotonic() - started)
