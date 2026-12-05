"""ATOM CLI: inspect, run, modules, pack, fetch, pack-images."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_inspect(args: argparse.Namespace) -> int:
    from atom.core.ingest import fingerprint
    from atom.data import DatasetPackage

    with DatasetPackage.open(args.package) as pkg:
        fp = fingerprint(pkg, sample_rows=args.sample_rows)
    if args.json:
        print(json.dumps(fp.to_dict(), indent=2))
        return 0

    m = pkg.manifest
    print(f"package    : {m.name}  [{m.manifest_version}]")
    print(f"id         : {fp.package_id[:19]}…")
    print(f"modality   : {fp.modality} / {fp.dataset_type}")
    print("samples    : " + "  ".join(f"{s}={c:,}" for s, c in fp.counts.items()))
    print(f"columns    : {fp.n_columns}  (profiled {fp.sampled_rows:,} train rows)")
    roles = ", ".join(f"{k}={v}" for k, v in fp.roles.items() if v) or "(none declared)"
    print(f"roles      : {roles}")
    if fp.target_classes:
        top = list(fp.target_classes.items())[:8]
        rest = len(fp.target_classes) - len(top)
        line = "  ".join(f"{k or '∅'}:{v:,}" for k, v in top)
        print(f"target dist: {line}" + (f"  (+{rest} more)" if rest > 0 else ""))
    if fp.quality_flags:
        print("flags      : " + "; ".join(fp.quality_flags))
    n_show = min(len(fp.columns), args.columns)
    if n_show:
        print(f"--- columns (first {n_show}) ---")
        for c in fp.columns[:n_show]:
            extra = f"  inf={c.inf_rate:.1%}" if c.inf_rate else ""
            print(
                f"  {c.name:<40} {c.dtype:<8} missing={c.missing_rate:.1%}"
                f" distinct≈{c.distinct_sampled}{extra}"
            )
    return 0


def _confirm_gate(task, fp, assume_yes: bool) -> bool:
    print("=== inferred task (confirm gate) ===")
    print(f"  family   : {task.family.value}"
          + (f" / {task.setting.value}" if task.setting else ""))
    print(f"  target   : {task.target}   metric: {task.primary_metric}"
          + (f"   classes: {task.n_classes}" if task.n_classes else ""))
    if task.imbalanced:
        print("  note     : severe class imbalance (rare-class classification)")
    for n in task.notes:
        print(f"  note     : {n}")
    if assume_yes:
        print("  proceeding (--yes)")
        return True
    if not sys.stdin.isatty():  # batch job / pipe: nobody to ask
        print("  proceeding (stdin is not a terminal — pass --yes to make this explicit)")
        return True
    return input("proceed with this task? [y/N] ").strip().lower() in ("y", "yes")


def _cmd_run(args: argparse.Namespace) -> int:
    from atom.core.run import run_package

    outcome = run_package(
        args.package,
        target=args.target,
        wall_clock_s=args.time_budget,
        max_trials=args.max_trials,
        min_trials=args.min_trials,
        max_rows=args.max_rows,
        out_root=args.out,
        kb_root=args.kb,
        force_task=args.task,
        include_experimental=args.include_experimental,
        only_methods=({m.strip() for m in args.methods.split(",") if m.strip()}
                      if args.methods else None),
        seed=args.seed,
        confirm=lambda task, fp: _confirm_gate(task, fp, args.yes),
        progress=lambda s: print(f"  {s}"),
        kb_read_roots=args.kb_shared,
        verify=not args.no_verify,
    )
    from atom.registries.metrics.basic import metric_value

    print("=== result ===")
    print(f"  final    : {outcome.final_kind}   trials: {outcome.n_trials}"
          f"   elapsed: {outcome.elapsed_s:.0f}s")
    if outcome.val_score == outcome.val_score:  # NaN for descriptive (anomaly) runs
        shown = metric_value(outcome.task.primary_metric, outcome.val_score)
        print(f"  val      : {outcome.task.primary_metric}={shown:.4f}")
    print("  test     : " + "  ".join(f"{k}={v:.4f}" for k, v in outcome.test_metrics.items()))
    print(f"  artifacts: {outcome.run_dir}")
    return 0


def _cmd_modules(args: argparse.Namespace) -> int:
    from atom.registries import all_modules, discover, lifecycle_of
    from atom.registries.builtins import load_builtins

    load_builtins()
    n_ext = discover()
    if n_ext:
        print(f"(discovered {n_ext} external module(s) via entry points)")
    modules = sorted(all_modules(), key=lambda m: (m.declares().kind.value, m.declares().name))
    if args.action == "list":
        for m in modules:
            d = m.declares()
            fams = ",".join(sorted(f.value for f in d.task_families))
            print(f"  {d.kind.value:<14} {d.name}@{d.version:<6} [{lifecycle_of(m)}] "
                  f"{d.category:<20} {fams}")
        return 0
    failures = 0
    for m in modules:
        status = _smoke(m)
        print(f"  {'PASS' if status == 'PASS' else 'FAIL':<5} {m.declares().name}"
              + ("" if status == "PASS" else f"  ({status})"))
        failures += status != "PASS"
    print(f"{len(modules) - failures}/{len(modules)} modules pass the smoke gate")
    return 1 if failures else 0


def _smoke(module) -> str:
    """Contract-conformance smoke: declaration valid + a tiny synthetic run."""
    import numpy as np

    from atom.contract import ModuleKind, Operation, RunContext, TaskFamily

    d = module.declares()
    problems = d.validate()
    if problems:
        return "; ".join(problems)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    try:
        if d.kind is ModuleKind.PREPROCESSING:
            Xn = X.copy()
            Xn[0, 0] = np.nan
            r = module.run(RunContext(Operation.FIT, {"X": Xn}))
            module.run(RunContext(Operation.TRANSFORM, {"X": Xn}, artifacts=r.artifacts))
        elif d.kind is ModuleKind.METHOD:
            fam = next(iter(d.task_families))
            if fam in (TaskFamily.CLASSIFICATION, TaskFamily.REGRESSION):
                y = ((X[:, 0] > 0).astype(str) if fam is TaskFamily.CLASSIFICATION
                     else X[:, 0] * 2 + 1)
                r = module.run(RunContext(Operation.FIT, {"X": X, "y": y}))
                module.run(RunContext(Operation.SCORE, {"X": X}, artifacts=r.artifacts))
            elif fam is TaskFamily.DIMENSION_REDUCTION:
                r = module.run(RunContext(Operation.FIT, {"X": X, "y": None}))
                module.run(RunContext(Operation.TRANSFORM, {"X": X}, artifacts=r.artifacts))
            else:  # clustering, anomaly
                r = module.run(RunContext(Operation.FIT, {"X": X, "y": None}))
                module.run(RunContext(Operation.SCORE, {"X": X}, artifacts=r.artifacts))
        elif d.kind is ModuleKind.METRIC:
            fam = next(iter(d.task_families))
            pred = (X[:, 0] > 0).astype(str)
            data = {"y_true": pred, "pred": pred, "X": X}
            if fam is TaskFamily.REGRESSION:
                data = {"y_true": X[:, 0], "pred": X[:, 0]}
            module.run(RunContext(Operation.SCORE, data))
        return "PASS"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def _cmd_fetch(args: argparse.Namespace) -> int:
    """Fetch a remote dataset and convert it into an ADP (packager source)."""
    if not args.source.startswith("kaggle:"):
        print("supported sources: kaggle:<owner/dataset>", file=sys.stderr)
        return 2
    try:
        import kagglehub
    except ImportError:
        print("kagglehub not installed — pip install 'atom-ai[kaggle]'", file=sys.stderr)
        return 2
    import os

    slug = args.source.split(":", 1)[1]
    try:
        path = kagglehub.dataset_download(slug)
    except Exception as exc:
        msg = str(exc)
        if "permission" in msg.lower() or "403" in msg or "authenticated" in msg.lower():
            print(f"'{slug}' requires a Kaggle login/consent — add credentials to "
                  "~/.kaggle/kaggle.json or choose a public dataset", file=sys.stderr)
        else:
            print(f"download failed for '{slug}': {msg[:200]}", file=sys.stderr)
        return 1
    csvs = sorted((os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs
                   if f.lower().endswith(".csv")), key=os.path.getsize, reverse=True)
    if not csvs:
        print(f"no CSV files in {slug} ({path}) — pack manually", file=sys.stderr)
        return 1
    if args.file:
        named = [c for c in csvs if os.path.basename(c) == args.file]
        if not named:  # never silently pack a different file than the one asked for
            print(f"--file {args.file!r} not found in {slug}; available: "
                  + ", ".join(sorted(os.path.basename(c) for c in csvs)[:20]), file=sys.stderr)
            return 1
        csvs = named
    name = args.name or slug.replace("/", "-")
    root = _pack_csv_with_help(csvs[0], args.out, name=name, target=args.target,
                               split=getattr(args, "split", None),
                               modality=getattr(args, "type", "tabular"))
    print(f"fetched {slug} ({os.path.basename(csvs[0])}) -> ADP: {root}")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    if args.type == "timeseries":
        if args.test or args.test_last:
            raise SystemExit("--test / --test-last are not supported with --type timeseries")
        from atom.data import pack_timeseries_csv
        try:
            root = pack_timeseries_csv(args.csv, args.out, name=args.name, target=args.target,
                                       time_col=args.time, group_col=args.group, split=args.split,
                                       layout=args.ts_layout)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"wrote ADP: {root}  (type: timeseries -> per-sequence features)")
        return 0
    root = _pack_csv_with_help(args.csv, args.out, name=args.name, target=args.target,
                               split=args.split, modality=args.type,
                               test_csv=args.test, test_last=args.test_last)
    import json
    from pathlib import Path

    n = json.loads((Path(root) / "manifest.json").read_text())["counts"]["samples"]
    print(f"wrote ADP: {root}  (type: {args.type})")
    print(f"  rows: train={n['train']:,}  val={n['val']:,}  test={n['test']:,}"
          + ("  (test split fixed by --test / --test-last)"
             if args.test or args.test_last else ""))
    return 0


def _pack_csv_with_help(csv_path, out, name, target, split=None, modality="tabular",
                        test_csv=None, test_last=None):
    """pack_csv, but a wrong --target dies with the header + a suggestion
    instead of a traceback (grad-admissions: 'Chance of Admit ' vs no space)."""
    from atom.data import pack_csv

    try:
        return pack_csv(csv_path, out, name=name, target=target, split=split,
                        modality=modality, test_csv=test_csv, test_last=test_last)
    except ValueError as exc:
        if any(flag in str(exc) for flag in ("--split", "--type", "--test")):  # bad flag
            raise SystemExit(str(exc)) from exc
        if not (target and "not in CSV header" in str(exc)):
            raise
        import csv as _csv
        import difflib
        import os
        from pathlib import Path

        from atom.data.packager import open_text_tolerant

        with open_text_tolerant(Path(csv_path)) as fh:  # same decoding as pack (BOM, cp1252)
            header = [h.strip() for h in next(_csv.reader(fh), [])]  # pack strips too
        close = difflib.get_close_matches(target, header, n=1, cutoff=0.6)
        hint = f" — did you mean {close[0]!r}?" if close else ""
        raise SystemExit(
            f"target column {target!r} is not in {os.path.basename(csv_path)}{hint}\n"
            f"columns: {', '.join(header[:25])}") from exc


def _quiet_library_noise() -> None:
    """CLI-only: mute sklearn chatter that buries ATOM's own output (a
    120s run logged hundreds of ConvergenceWarnings). Library users keep
    full warnings."""
    import warnings

    warnings.filterwarnings("ignore", message=".*failed to converge.*")
    warnings.filterwarnings("ignore", message=".*y_pred contains classes not in y_true.*")
    warnings.filterwarnings("ignore", message=".*The least populated class in y.*")
    warnings.filterwarnings("ignore", message=".*ill-conditioned matrix.*")
    # SVC(probability=True) is deprecated in sklearn 1.9; it still works and we
    # rely on its calibrated proba. Silence the per-fit spam (hundreds/run).
    # TODO: migrate to CalibratedClassifierCV(SVC(), ensemble=False) before 1.11.
    warnings.filterwarnings("ignore", message=".*probability.*parameter was deprecated.*")
    try:
        from sklearn.exceptions import ConvergenceWarning

        warnings.filterwarnings("ignore", category=ConvergenceWarning)
    except ImportError:
        pass


def main(argv: list[str] | None = None) -> int:
    _quiet_library_noise()
    parser = argparse.ArgumentParser(prog="atom", description="ATOM — AuTO ai Machine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="profile a dataset package (zip or folder)")
    p_inspect.add_argument("package")
    p_inspect.add_argument("--json", action="store_true", help="emit the full fingerprint as JSON")
    p_inspect.add_argument("--sample-rows", type=int, default=50_000)
    p_inspect.add_argument("--columns", type=int, default=12, help="max columns to display")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser("run", help="AutoAI run: package -> trained model + provenance")
    p_run.add_argument("package")
    p_run.add_argument("--target", help="target column (overrides/completes manifest roles)")
    p_run.add_argument("--time-budget", type=float, default=120.0, metavar="SECONDS")
    p_run.add_argument("--max-trials", type=int)
    p_run.add_argument("--min-trials", type=int)
    p_run.add_argument("--max-rows", type=int, default=100_000)
    p_run.add_argument("--out", default="runs")
    p_run.add_argument("--kb", help="meta-KB root (default: $ATOM_HOME/metakb or ~/.atom/metakb)")
    p_run.add_argument("--kb-shared", action="append", metavar="DIR",
                       help="extra meta-KB to warm-start from, never written (repeatable) — "
                            "e.g. the shared lab KB next to a per-job --kb")
    p_run.add_argument("--no-verify", action="store_true",
                       help="skip checking the processed splits against the manifest checksums")
    p_run.add_argument("--task", choices=["classification", "regression", "clustering",
                                          "anomaly-detection"],
                       help="override the inferred task family")
    p_run.add_argument("--include-experimental", action="store_true",
                       help="let experimental (unpromoted) modules join the search")
    p_run.add_argument("--methods", metavar="A,B,C",
                       help="restrict the search to these methods (comma-separated), "
                            "e.g. neural-net-mlp,random-forest,xgboost")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--yes", "-y", action="store_true", help="skip the confirm gate")
    p_run.set_defaults(func=_cmd_run)

    p_mod = sub.add_parser("modules", help="list registered modules / run the smoke gate")
    p_mod.add_argument("action", choices=["list", "verify"])
    p_mod.set_defaults(func=_cmd_modules)

    p_pack = sub.add_parser("pack", help="convert a loose CSV into an ATOM Dataset Package")
    p_pack.add_argument("csv")
    p_pack.add_argument("--out", "-o", default=".", help="output directory")
    p_pack.add_argument("--name", help="package name (default: CSV stem)")
    p_pack.add_argument("--target", help="target/label column name")
    p_pack.add_argument("--split", metavar="TRAIN/VAL/TEST",
                        help="split ratios e.g. 0.7/0.15/0.15, or 'auto' (size-based); "
                             "default 0.8/0.1/0.1")
    p_pack.add_argument("--test", metavar="TEST_CSV",
                        help="a second CSV (same columns) whose rows ARE the test split; "
                             "the main CSV is then training data only (train + val)")
    p_pack.add_argument("--test-last", metavar="N|FRACTION",
                        help="use the LAST rows of the CSV, in file order, as the test split: "
                             "a row count (300) or a fraction (0.3); the rest is train + val")
    p_pack.add_argument("--type", choices=["tabular", "text", "timeseries"], default="tabular",
                        help="declared input type (ADR-0008); routes methods at run time")
    p_pack.add_argument("--time", help="time column (required for --type timeseries)")
    p_pack.add_argument("--group", help="sequence/entity id column (required for --type timeseries)")
    p_pack.add_argument("--ts-layout", choices=["features", "raw"], default="features",
                        help="timeseries layout: 'features' (summary stats, torch-free) or "
                             "'raw' (padded sequences for conv1d/lstm)")
    p_pack.set_defaults(func=_cmd_pack)

    p_fetch = sub.add_parser("fetch", help="fetch kaggle:<slug> and convert to an ADP")
    p_fetch.add_argument("source")
    p_fetch.add_argument("--target", help="target column for the packed ADP")
    p_fetch.add_argument("--file", help="specific CSV inside the dataset (default: largest)")
    p_fetch.add_argument("--name")
    p_fetch.add_argument("--out", "-o", default=".")
    p_fetch.add_argument("--split", metavar="TRAIN/VAL/TEST",
                         help="split ratios e.g. 0.7/0.15/0.15, or 'auto'; default 0.8/0.1/0.1")
    p_fetch.add_argument("--type", choices=["tabular", "text", "timeseries"], default="tabular",
                         help="declared input type (ADR-0008); routes methods at run time")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_pimg = sub.add_parser("pack-images",
                            help="convert an image folder (class-per-subfolder) into an ADP")
    p_pimg.add_argument("folder")
    p_pimg.add_argument("--out", "-o", default=".")
    p_pimg.add_argument("--name")
    p_pimg.set_defaults(func=_cmd_pack_images)

    args = parser.parse_args(argv)
    from atom.errors import AtomError

    try:
        return args.func(args)
    except AtomError as exc:  # a reason the user can act on: message, not traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_pack_images(args: argparse.Namespace) -> int:
    from atom.data import pack_images

    root = pack_images(args.folder, args.out, name=args.name)
    print(f"wrote image ADP: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
