"""Regression tests for the code-review fixes: each test pins one bug that
used to produce a silently wrong result (or no result at all)."""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest

from atom.contract import Modality, ModuleKind, Operation, RunContext, TaskFamily
from atom.core.dataset import load_matrix
from atom.core.ingest import fingerprint
from atom.core.run import _tuned_threshold, run_package
from atom.core.task_inference import TaskSpec
from atom.data import DatasetPackage, pack_csv
from atom.errors import AtomError
from atom.registries import find
from atom.registries.builtins import load_builtins
from atom.registries.metrics.basic import metric_value

load_builtins()


def _write(path, header, rows):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _binary_adp(tmp_path, n=600, name="bin", seed=0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        pos = rng.random() < 0.4
        rows.append([round(rng.gauss(2.0 if pos else 0.0, 1), 3), round(rng.gauss(0, 1), 3),
                     "yes" if pos else "no"])
    return pack_csv(_write(tmp_path / f"{name}.csv", ["x1", "x2", "y"], rows),
                    tmp_path, name=name, target="y")


def _method(name, family=TaskFamily.CLASSIFICATION):
    return next(m for m in find(ModuleKind.METHOD, family, Modality.TABULAR)
                if m.declares().name == name)


# --- model selection never mixes metrics ---------------------------------------

def test_hard_label_classifier_is_scored_on_roc_auc_too():
    """A classifier without probabilities (perceptron) used to be ranked by
    ACCURACY against other methods' ROC-AUC. Binary truth always yields
    roc_auc now; for hard labels it equals balanced accuracy."""
    metric = find(ModuleKind.METRIC, TaskFamily.CLASSIFICATION, Modality.TABULAR)[0]
    y = np.array(["neg"] * 90 + ["pos"] * 10, dtype=object)
    pred = np.array(["neg"] * 100, dtype=object)  # majority vote: 90% accurate
    m = metric.run(RunContext(Operation.SCORE, {"y_true": y, "pred": pred})).metrics
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["roc_auc"] == pytest.approx(0.5) == pytest.approx(m["balanced_accuracy"])


def test_missing_primary_metric_is_an_error_not_a_fallback():
    from atom.core.dataset import TabularMatrix
    from atom.core.evaluation import Evaluator

    spec = TaskSpec(family=TaskFamily.CLASSIFICATION, modality=Modality.TABULAR,
                    target="y", primary_metric="roc_auc", n_classes=2)
    ev = Evaluator(spec, TabularMatrix(X=np.zeros((2, 1)), y=None, features=["a"]))
    with pytest.raises(ValueError, match="roc_auc"):
        ev.oriented({"accuracy": 0.9, "f1_macro": 0.5})


def test_metric_value_is_not_abs():
    assert metric_value("rmse", -2.5) == 2.5        # loss metric: stored negated
    assert metric_value("r2", -0.3) == -0.3         # higher-is-better, can be negative
    assert metric_value("silhouette", -0.2) == -0.2


def test_regression_leaderboard_is_best_first(tmp_path):
    rng = random.Random(1)
    rows = [[x := round(rng.uniform(-3, 3), 3), round(rng.gauss(0, 1), 3),
             round(x * x + rng.gauss(0, 0.2), 3)] for _ in range(700)]
    adp = pack_csv(_write(tmp_path / "reg.csv", ["a", "b", "y"], rows), tmp_path,
                   name="reg", target="y")
    out = run_package(str(adp), wall_clock_s=20, max_trials=9, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"), seed=0)
    lb = [r for r in json.loads((Path(out.run_dir) / "metrics.json").read_text())["leaderboard"]
          if r["status"] == "scored"]
    assert len(lb) >= 2
    rmse = [r["best_score"] for r in lb]
    assert rmse == sorted(rmse)  # lowest rmse first (it used to be highest first)


# --- data plane ----------------------------------------------------------------

def test_run_rejects_a_mistyped_target(tmp_path):
    """`--target Y` on a package whose target is `y` used to train on the last
    loaded column and report a perfect score."""
    adp = _binary_adp(tmp_path)
    with pytest.raises(AtomError, match="did you mean 'y'"):
        run_package(str(adp), target="Y", wall_clock_s=5, out_root=str(tmp_path / "r"),
                    kb_root=str(tmp_path / "kb"))
    with DatasetPackage.open(adp) as pkg:
        with pytest.raises(ValueError, match="target column 'nope'"):
            load_matrix(pkg, fingerprint(pkg), "train", "nope")


def test_padded_categories_still_one_hot(tmp_path):
    """Adult-style CSV ('39, Private, >50K'): every cell carries a leading
    space. The vocabulary must match what the loader looks up."""
    rng = random.Random(0)
    src = tmp_path / "adult.csv"
    with src.open("w") as fh:
        fh.write("age, workclass, income\n")
        for _ in range(400):
            fh.write(f"{rng.randint(18, 70)}, {rng.choice(['Private', 'State-gov'])}, "
                     f"{rng.choice(['>50K', '<=50K'])}\n")
    adp = pack_csv(src, tmp_path, name="adult", target="income")
    with DatasetPackage.open(adp) as pkg:
        fp = fingerprint(pkg)
        m = load_matrix(pkg, fp, "train", "income")
    onehot = [i for i, f in enumerate(m.features) if f.startswith("workclass=")]
    assert sorted(m.features[i] for i in onehot) == ["workclass=Private", "workclass=State-gov"]
    assert m.X[:, onehot].sum() == m.n  # exactly one hot cell per row
    assert set(fp.target_classes) == {">50K", "<=50K"}


def test_pack_types_a_column_from_all_its_values(tmp_path):
    """Integers first, decimals later: typing from the first 1000 train rows
    stored int64 and nulled every decimal."""
    rng = random.Random(0)
    rows = [[str(rng.randint(1, 99)) if i < 2000 else f"{rng.uniform(1, 99):.2f}", i % 2]
            for i in range(3000)]
    adp = pack_csv(_write(tmp_path / "p.csv", ["price", "y"], rows), tmp_path,
                   name="p", target="y")
    with DatasetPackage.open(adp) as pkg:
        table = pkg.read_split("train")
    assert str(table.schema.field("price").type) == "double"
    assert table.column("price").null_count == 0


def test_profile_samples_the_whole_split_not_its_head(tmp_path):
    """A class / category that only appears late in the file must be seen."""
    rng = random.Random(0)
    rows = [[round(rng.gauss(0, 1), 3), "Busan" if i >= 3000 else rng.choice(["Seoul", "Daejeon"]),
             "c" if i >= 3000 else rng.choice(["a", "b"])] for i in range(4000)]
    adp = pack_csv(_write(tmp_path / "late.csv", ["x", "city", "y"], rows), tmp_path,
                   name="late", target="y")
    with DatasetPackage.open(adp) as pkg:
        fp = fingerprint(pkg, sample_rows=400)
    assert set(fp.target_classes) == {"a", "b", "c"}
    assert "Busan" in next(c for c in fp.columns if c.name == "city").categories


def test_class_count_is_corrected_from_the_loaded_labels(tmp_path):
    """Even if the profile under-counts classes, the run must not pick roc_auc
    for a 3-class problem."""
    rng = random.Random(0)
    rows = [[round(rng.gauss({"a": 0, "b": 3, "c": 6}[c], 1), 3), c]
            for c in (rng.choice("abc") for _ in range(900))]
    adp = pack_csv(_write(tmp_path / "m.csv", ["x", "y"], rows), tmp_path, name="m", target="y")

    seen = {}

    def confirm(task, fp):
        task.n_classes, task.primary_metric = 2, "roc_auc"  # simulate a bad profile
        seen["task"] = task
        return True

    out = run_package(str(adp), wall_clock_s=10, max_trials=3, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"), only_methods={"logistic-regression"},
                      confirm=confirm)
    assert out.task.n_classes == 3 and out.task.primary_metric == "f1_macro"


def test_bom_and_split_multibyte_probe(tmp_path, monkeypatch):
    from atom.data import packager

    src = tmp_path / "bom.csv"
    src.write_bytes("﻿id,x,y\n".encode() + b"".join(
        f"{i},{i % 7},{i % 2}\n".encode() for i in range(100)))
    adp = pack_csv(src, tmp_path, name="bom", target="y")
    with DatasetPackage.open(adp) as pkg:
        assert pkg.manifest.columns[0].name == "id"  # no '﻿' prefix

    # A large file is probed on a prefix; a prefix that ends mid-character is
    # still UTF-8 (it used to be misread as cp1252).
    monkeypatch.setattr(packager, "PROBE_WHOLE_BELOW", 64)
    big = tmp_path / "ko.csv"
    big.write_bytes("도시,값\n".encode() + "서울특별시,1\n".encode() * 50)
    for cut in (32, 33, 34):  # at least one of these lands inside a 3-byte char
        monkeypatch.setattr(packager, "PROBE_BYTES", cut)
        with packager.open_text_tolerant(big) as fh:
            assert fh.readline().strip() == "도시,값"
            assert fh.readline().strip() == "서울특별시,1"


def test_tampered_package_is_refused_unless_no_verify(tmp_path):
    adp = _binary_adp(tmp_path)
    manifest = adp / "manifest.json"
    doc = json.loads(manifest.read_text())
    doc["checksums"]["processed/train.parquet"] = "sha256:" + "0" * 64
    manifest.write_text(json.dumps(doc))
    kw = dict(wall_clock_s=6, max_trials=2, out_root=str(tmp_path / "r"),
              kb_root=str(tmp_path / "kb"), only_methods={"logistic-regression"})
    with pytest.raises(AtomError, match="integrity check failed"):
        run_package(str(adp), **kw)
    assert run_package(str(adp), verify=False, **kw).n_trials > 0


# --- search --------------------------------------------------------------------

def _orchestrator(n=200, seq_shape=None, **kw):
    from atom.core.dataset import TabularMatrix
    from atom.core.evaluation import Evaluator
    from atom.core.orchestrator import Budget, Orchestrator

    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = np.where(X[:, 0] > 0, "a", "b").astype(object)
    train = TabularMatrix(X=X, y=y, features=list("abcd"), seq_shape=seq_shape)
    spec = TaskSpec(family=TaskFamily.CLASSIFICATION, modality=Modality.TABULAR,
                    target="y", primary_metric="roc_auc", n_classes=2)
    return Orchestrator(spec, train, Evaluator(spec, train), Budget(wall_clock_s=30), **kw)


def test_every_method_gets_a_turn_before_any_gets_two():
    orch = _orchestrator()
    n = len(orch.methods)
    assert n > orch.batch_size  # otherwise the test proves nothing
    first_pass = [name for _ in range(-(-n // orch.batch_size))
                  for name in orch._next_methods(orch.batch_size)][:n]
    assert sorted(first_pass) == sorted(orch.methods)


def test_sequence_models_stay_out_of_plain_tabular_search():
    seq = {m.declares().name for m in find(ModuleKind.METHOD, TaskFamily.CLASSIFICATION,
                                           Modality.TABULAR)
           if "sequence" in m.declares().tags}
    if not seq:
        pytest.skip("torch not installed (no sequence models registered)")
    assert not seq & set(_orchestrator().methods)                    # plain tabular
    assert seq <= set(_orchestrator(seq_shape=(1, 4)).methods)       # raw sequences
    assert set(_orchestrator(only_methods=set(seq)).methods) == seq  # named explicitly


def test_cv_folds_keep_the_sequence_shape():
    """Small-data mode rebuilt the fold matrix without seq_shape, so deep nets
    were scored as 1-channel models and then refit multi-channel."""
    from atom.core.dataset import TabularMatrix
    from atom.core.evaluation import Evaluator
    from atom.core.orchestrator.pipeline import PipelineSpec

    seen = []
    lr = _method("logistic-regression")

    class Spy:
        def run(self, ctx):
            if ctx.operation is Operation.FIT:
                seen.append(ctx.data.get("seq_shape"))
            return lr.run(ctx)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 6))
    y = np.where(X[:, 0] > 0, "a", "b").astype(object)
    train = TabularMatrix(X=X, y=y, features=[f"f{i}" for i in range(6)], seq_shape=(2, 3))
    spec = TaskSpec(family=TaskFamily.CLASSIFICATION, modality=Modality.TABULAR,
                    target="y", primary_metric="roc_auc", n_classes=2)
    Evaluator(spec, train, cv_folds=3).evaluate_spec(
        PipelineSpec(preprocessing=[], method={"name": "spy", "version": "1", "config": {}}),
        {"spy": Spy()}, train, 1.0, seed=0)
    assert seen == [(2, 3)] * 3


def test_cost_estimate_respects_the_declared_exponent():
    orch = _orchestrator(only_methods={"support-vector-machine", "logistic-regression"})
    for name in orch.methods:
        orch._cost[(name, 0.1)] = (1.0, 1)
    assert orch.trial_cost_estimate("logistic-regression", 1.0) == pytest.approx(10.0)
    assert orch.trial_cost_estimate("support-vector-machine", 1.0) == pytest.approx(100.0)


def test_trial_past_the_budget_is_interrupted():
    import threading
    import time

    from atom.core.orchestrator.search import TrialTimeout, _deadline

    if threading.current_thread() is not threading.main_thread():
        pytest.skip("SIGALRM needs the main thread")
    started = time.monotonic()
    with pytest.raises(TrialTimeout), _deadline(0.2):
        while time.monotonic() - started < 5:
            sum(range(1000))
    assert time.monotonic() - started < 2


# --- honest reporting ----------------------------------------------------------

def _proba(p):
    p = np.asarray(p, dtype=float)
    return {"proba": np.column_stack([1 - p, p]), "classes": ["n", "y"],
            "pred": np.where(p >= 0.5, "y", "n").astype(object)}


def test_threshold_is_accepted_on_val_and_reported_whatever_test_says():
    msgs = []
    # val: every positive scores 0.3-0.45 -> a lower cut is clearly better on val
    val_y = np.array(["n"] * 50 + ["y"] * 50, dtype=object)
    val = _proba(np.r_[np.linspace(0.05, 0.25, 50), np.linspace(0.30, 0.45, 50)])
    # test: the tuned cut is WORSE than 0.5 there — it must be reported anyway
    test_y = np.array(["n"] * 50 + ["y"] * 50, dtype=object)
    test = _proba(np.r_[np.linspace(0.30, 0.49, 50), np.linspace(0.55, 0.9, 50)])
    metrics = {"balanced_accuracy": 1.0}
    _tuned_threshold(val_y, val, test_y, test, metrics, msgs.append)
    assert metrics["decision_threshold"] < 0.5
    assert metrics["balanced_accuracy_tuned"] < 1.0  # not hidden for being worse

    # no gain on val -> nothing reported, even though a cut would help on test
    metrics = {"balanced_accuracy": 0.5}
    val2 = _proba(np.r_[np.linspace(0.05, 0.4, 50), np.linspace(0.6, 0.9, 50)])
    test2 = _proba(np.r_[np.linspace(0.05, 0.2, 50), np.linspace(0.30, 0.45, 50)])
    _tuned_threshold(val_y, val2, test_y, test2, metrics, msgs.append)
    assert "decision_threshold" not in metrics


def test_failed_run_still_leaves_provenance(tmp_path):
    adp = _binary_adp(tmp_path)  # string target: regression cannot fit it
    with pytest.raises(AtomError, match="no successful trials"):
        run_package(str(adp), force_task="regression", wall_clock_s=8, max_trials=3,
                    out_root=str(tmp_path / "r"), kb_root=str(tmp_path / "kb"))
    (run_dir,) = (tmp_path / "r").iterdir()
    run = json.loads((run_dir / "provenance" / "run.json").read_text())
    assert run["status"] == "failed" and "no successful trials" in run["error"]
    trials = (run_dir / "provenance" / "trials.jsonl").read_text().splitlines()
    assert trials and all(json.loads(t)["status"] == "error" for t in trials)


def test_successful_run_is_marked_complete_with_live_trials(tmp_path):
    adp = _binary_adp(tmp_path)
    out = run_package(str(adp), wall_clock_s=8, max_trials=4, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"), only_methods={"logistic-regression"})
    run = json.loads((Path(out.run_dir) / "provenance" / "run.json").read_text())
    assert run["status"] == "complete" and "data" in run
    n = len((Path(out.run_dir) / "provenance" / "trials.jsonl").read_text().splitlines())
    assert n == out.n_trials


def test_run_dirs_never_collide(tmp_path):
    from atom.core.provenance import RunWriter

    a, b = RunWriter(tmp_path, "same"), RunWriter(tmp_path, "same")
    a.close(), b.close()
    assert a.dir != b.dir and a.dir.is_dir() and b.dir.is_dir()


def test_supervised_task_without_target_says_so(tmp_path):
    adp = pack_csv(_write(tmp_path / "u.csv", ["a", "b"], [[i, i % 5] for i in range(300)]),
                   tmp_path, name="u")
    with pytest.raises(AtomError, match="needs a labeled target"):
        run_package(str(adp), force_task="classification", wall_clock_s=5,
                    out_root=str(tmp_path / "r"), kb_root=str(tmp_path / "kb"))


# --- modules, ensemble, registry, meta-KB ---------------------------------------

def test_xgboost_takes_string_labels_and_exports(tmp_path):
    pytest.importorskip("xgboost")
    m = _method("xgboost")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = np.where(X[:, 0] > 0, "up", "down").astype(object)
    art = m.run(RunContext(Operation.FIT, {"X": X, "y": y}, config={"n_estimators": 20})).artifacts
    out = m.run(RunContext(Operation.SCORE, {"X": X}, artifacts=art)).outputs
    assert out["classes"] == ["down", "up"] and set(out["pred"]) <= {"down", "up"}
    assert (out["pred"] == y).mean() > 0.9

    pytest.importorskip("onnxmltools")
    adp = _binary_adp(tmp_path)
    run = run_package(str(adp), wall_clock_s=15, max_trials=4, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"), only_methods={"xgboost"})
    manifest = json.loads((Path(run.run_dir) / "manifest.json").read_text())
    assert manifest["deployable"] is True
    import onnxruntime as ort

    sess = ort.InferenceSession(str(Path(run.run_dir) / manifest["graphs"][0]["file"]),
                                providers=["CPUExecutionProvider"])
    labels = sess.run(None, {"X": np.zeros((3, 2), dtype=np.float32)})[0]
    assert set(np.asarray(labels).astype(str)) <= {"yes", "no"}  # real labels, not 0/1


def test_lightgbm_exports(tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("onnxmltools")
    adp = _binary_adp(tmp_path)
    run = run_package(str(adp), wall_clock_s=15, max_trials=4, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"), only_methods={"lightgbm"})
    manifest = json.loads((Path(run.run_dir) / "manifest.json").read_text())
    assert manifest["graphs"] and not any("error" in p for p in manifest["parity"])


def test_ensemble_label_map_comes_from_members_only():
    """A class seen only in validation must not be inserted into the label
    list: it would shift label_map against the graphs' probability columns."""
    from atom.core.dataset import TabularMatrix
    from atom.core.ensemble import greedy_ensemble
    from atom.core.evaluation import Evaluator

    spec = TaskSpec(family=TaskFamily.CLASSIFICATION, modality=Modality.TABULAR,
                    target="y", primary_metric="f1_macro", n_classes=3)
    y_val = np.array(["a", "c", "b", "c", "a", "c"], dtype=object)  # 'b' unknown to members
    out = {"pred": np.array(["a", "c", "c", "c", "a", "c"], dtype=object),
           "proba": np.array([[.9, .1], [.2, .8], [.4, .6], [.1, .9], [.8, .2], [.3, .7]]),
           "classes": ["a", "c"]}
    ev = Evaluator(spec, TabularMatrix(X=np.zeros((6, 1)), y=y_val, features=["f"]))
    ensemble, _ = greedy_ensemble(ev, [out], y_val)
    assert ensemble.classes == ["a", "c"]


def test_discover_is_idempotent(monkeypatch):
    import atom.registries.registry as reg
    from atom.contract import Declaration, Module, SearchSpace

    class Ext(Module):
        def declares(self):
            return Declaration(name="ext-idem", version="0.1", kind=ModuleKind.METHOD,
                               task_families=frozenset({TaskFamily.CLASSIFICATION}),
                               modalities=frozenset({Modality.TABULAR}))

        def space(self):
            return SearchSpace()

        def run(self, ctx):
            raise NotImplementedError

    class EP:
        value = "pkg.mod:ExtIdem"

        def load(self):
            return Ext

    monkeypatch.setattr(reg, "entry_points", lambda group: [EP()])
    assert reg.discover() == 1
    assert reg.discover() == 0  # second call: nothing new, no DuplicateModuleError


def test_metakb_reads_shared_roots_but_writes_only_its_own(tmp_path):
    from atom.metakb import MetaKB

    summary = {"family": "classification", "modality": "tabular", "n_rows": 1000,
               "n_features": 5, "n_classes": 2, "missing_mean": 0.0, "imbalanced": False}
    pipeline = {"preprocessing": [], "method": {"name": "m", "version": "1", "config": {}}}
    MetaKB(tmp_path / "shared").append(summary, "pkg-a", pipeline, 0.9, {}, 1.0, metric="roc_auc")
    mine = MetaKB(tmp_path / "mine", read_roots=[tmp_path / "shared"])
    assert [r["package_id"] for r in mine.nearest(summary)] == ["pkg-a"]
    mine.append(summary, "pkg-b", pipeline, 0.8, {}, 1.0, metric="roc_auc")
    assert len(MetaKB(tmp_path / "shared").records()) == 1  # shared store untouched
    assert {r["package_id"] for r in mine.records()} == {"pkg-a", "pkg-b"}


def test_exported_label_is_flat_for_qda_and_isolation_forest(tmp_path):
    """skl2onnx emits QDA labels as (1, n) and IsolationForest labels as (n, 1).
    Against native (n,) labels that raised (QDA) or broadcast into an n x n
    agreement matrix (~0.90 'agreement' -> never deployable). Graphs are
    repaired to a flat (n,) label and parity is measured row by row."""
    import onnxruntime as ort

    def label_shape(run_dir, manifest):
        d = len(manifest["signature"]["input"]["features"])
        sess = ort.InferenceSession(str(Path(run_dir) / manifest["graphs"][0]["file"]),
                                    providers=["CPUExecutionProvider"])
        return np.asarray(sess.run(None, {"X": np.zeros((4, d), dtype=np.float32)})[0]).shape

    adp = _binary_adp(tmp_path)
    run = run_package(str(adp), wall_clock_s=10, max_trials=3, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"),
                      only_methods={"quadratic-discriminant-analysis"})
    manifest = json.loads((Path(run.run_dir) / "manifest.json").read_text())
    assert manifest["deployable"] is True and label_shape(run.run_dir, manifest) == (4,)

    rng = random.Random(3)
    rows = [[round(rng.gauss(0, 1), 3), round(rng.gauss(0, 1), 3)] for _ in range(600)]
    unlabeled = pack_csv(_write(tmp_path / "u.csv", ["a", "b"], rows), tmp_path, name="u")
    run = run_package(str(unlabeled), wall_clock_s=10, out_root=str(tmp_path / "r"),
                      kb_root=str(tmp_path / "kb"))
    manifest = json.loads((Path(run.run_dir) / "manifest.json").read_text())
    assert run.final_kind == "anomaly-detector"
    assert manifest["parity"][0]["label_agreement"] >= 0.95
    assert manifest["deployable"] is True and label_shape(run.run_dir, manifest) == (4,)
