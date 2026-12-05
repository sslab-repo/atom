"""New capabilities: --split (custom + auto ratios) and the neural-net (MLP)
tabular classifier."""

import csv

import numpy as np
import pytest

from atom.data import DatasetPackage, pack_csv
from atom.data.packager import resolve_split
from atom.errors import AtomError


def test_resolve_split_default_custom_auto():
    assert resolve_split(None, 5000)[0] == {"train": 0.8, "val": 0.1, "test": 0.1}
    r, mode = resolve_split("0.7/0.15/0.15", 5000)
    assert mode == "custom" and abs(r["train"] - 0.7) < 1e-9
    r2, _ = resolve_split("70/15/15", 5000)          # normalized, same result
    assert abs(r2["train"] - 0.7) < 1e-9
    assert resolve_split("auto", 500)[0]["train"] == 0.70      # small data
    assert resolve_split("auto", 50_000)[0]["train"] == 0.80   # medium
    assert resolve_split("auto", 500_000)[0]["train"] == 0.90  # large


@pytest.mark.parametrize("bad", ["0.7/0.3", "a/b/c", "1/2/3/4", "0/0.5/0.5"])
def test_resolve_split_rejects_bad(bad):
    with pytest.raises(ValueError, match="--split"):
        resolve_split(bad, 1000)


def test_pack_respects_custom_split(tmp_path):
    csvp = tmp_path / "d.csv"
    with csvp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])
        for i in range(1000):
            w.writerow([i, i % 2])
    root = pack_csv(csvp, tmp_path, name="d", target="y", split="0.6/0.2/0.2")
    with DatasetPackage.open(root) as pkg:
        c = pkg.manifest.counts
        assert 0.55 < c["train"] / 1000 < 0.65      # ~60% train
        assert c["train"] + c["val"] + c["test"] == 1000
        assert pkg.manifest.split["mode"] == "custom"


def test_mlp_registered_and_exports_onnx():
    from atom.contract import Modality, ModuleKind, Operation, RunContext, TaskFamily
    from atom.registries import find
    from atom.registries.builtins import load_builtins
    load_builtins()
    names = {m.declares().name for m in find(ModuleKind.METHOD, TaskFamily.CLASSIFICATION,
                                             Modality.TABULAR)}
    assert "neural-net-mlp" in names
    mlp = next(m for m in find(ModuleKind.METHOD, TaskFamily.CLASSIFICATION, Modality.TABULAR)
               if m.declares().name == "neural-net-mlp")
    X = np.random.RandomState(0).normal(size=(120, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(str)
    art = mlp.run(RunContext(Operation.FIT, {"X": X, "y": y},
                  config={"hidden_layer_sizes": "32", "_seed": 0})).artifacts
    out = mlp.run(RunContext(Operation.SCORE, {"X": X}, artifacts=art)).outputs
    assert "proba" in out and len(out["pred"]) == 120


def test_expanded_classifier_set_registered():
    from atom.contract import Modality, ModuleKind, TaskFamily
    from atom.registries import find
    from atom.registries.builtins import load_builtins
    load_builtins()
    names = {m.declares().name for m in
             find(ModuleKind.METHOD, TaskFamily.CLASSIFICATION, Modality.TABULAR)}
    expected = {"logistic-regression", "decision-tree", "random-forest",
                "hist-gradient-boosting", "neural-net-mlp", "k-nearest-neighbors",
                "support-vector-machine", "gaussian-naive-bayes", "extra-trees",
                "gradient-boosting", "adaboost", "sgd-classifier",
                "linear-discriminant-analysis", "quadratic-discriminant-analysis",
                "perceptron"}
    assert expected <= names


def test_methods_filter_restricts_and_rejects_unknown(tmp_path):
    import csv

    from atom.core.run import run_package
    csvp = tmp_path / "d.csv"
    rng = __import__("random").Random(0)
    with csvp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "y"])
        for _ in range(400):
            k = rng.random() < 0.5
            w.writerow([rng.gauss(2 if k else 0, 1), rng.gauss(0, 1), "P" if k else "N"])
    from atom.data import pack_csv
    pkg = pack_csv(csvp, tmp_path, name="d", target="y")

    out = run_package(str(pkg), wall_clock_s=8, out_root=str(tmp_path / "r1"),
                      kb_root=str(tmp_path / "kb"), only_methods={"gaussian-naive-bayes"})
    assert out.n_trials > 0   # ran with just the one method

    with pytest.raises(AtomError, match="unknown"):
        run_package(str(pkg), wall_clock_s=5, out_root=str(tmp_path / "r2"),
                    kb_root=str(tmp_path / "kb"), only_methods={"nope"})


def _rows(path, n, start=0):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])
        for i in range(start, start + n):
            w.writerow([i, i % 2])
    return path


def _ids(pkg, split):
    return pkg.read_split(split).column("sample_id").to_pylist()


def test_pack_test_last_keeps_the_last_rows_as_test(tmp_path):
    """--test-last: the last rows of the file, in order, are the test split;
    everything before them is train + val (no hashing into test)."""
    src = _rows(tmp_path / "all.csv", 1000)
    for spec, n_test in (("0.3", 300), (300, 300), ("125", 125)):
        root = pack_csv(src, tmp_path / str(spec), name="p", target="y", test_last=spec)
        with DatasetPackage.open(root) as pkg:
            assert _ids(pkg, "test") == [f"all.csv#{i}" for i in range(1000 - n_test, 1000)]
            rest = {int(s.split("#")[1]) for sp in ("train", "val") for s in _ids(pkg, sp)}
            assert rest == set(range(1000 - n_test, 0 + 0)) | set(range(1000 - n_test))
            assert len(_ids(pkg, "val")) > 0
            assert pkg.manifest.split["test"] == {"last_rows": n_test}
            pkg.verify_processed()


def test_pack_separate_test_file_is_the_test_split(tmp_path):
    train = _rows(tmp_path / "train.csv", 700)
    test = tmp_path / "test.csv"            # same columns, different order
    with test.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "x"])
        for i in range(700, 1000):
            w.writerow([i % 2, i])
    root = pack_csv(train, tmp_path, name="p", target="y", test_csv=test)
    with DatasetPackage.open(root) as pkg:
        t = pkg.read_split("test")
        assert t.column("sample_id").to_pylist() == [f"test.csv#{i}" for i in range(300)]
        assert t.column("x").to_pylist() == list(range(700, 1000))  # columns re-ordered
        ids = _ids(pkg, "train") + _ids(pkg, "val")
        assert len(ids) == 700 and all(s.startswith("train.csv#") for s in ids)
        assert pkg.manifest.split["test"] == {"file": "test.csv"}
        assert {f.name for f in pkg.manifest.files} == {"train.csv", "test.csv"}


def test_pack_fixed_test_rejects_bad_input(tmp_path):
    src = _rows(tmp_path / "all.csv", 50)
    other = tmp_path / "other.csv"
    other.write_text("x,z\n1,2\n")
    for kw, msg in (({"test_last": "0"}, "row count"), ({"test_last": 50}, "leave both"),
                    ({"test_last": "abc"}, "row count"), ({"test_csv": other}, "same columns"),
                    ({"test_csv": other, "test_last": 5}, "alternatives")):
        with pytest.raises(ValueError, match=msg):
            pack_csv(src, tmp_path / "bad", name="p", target="y", **kw)


def test_default_hash_split_still_fills_test(tmp_path):
    root = pack_csv(_rows(tmp_path / "all.csv", 1000), tmp_path, name="p", target="y")
    with DatasetPackage.open(root) as pkg:
        counts = pkg.manifest.counts
    assert 60 < counts["test"] < 140 and 60 < counts["val"] < 140 and counts["train"] > 700
