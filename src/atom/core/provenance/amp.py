"""ATOM Model Package export (ADR-0004).

The unit of export is the inference PIPELINE (fitted preprocessing fused
with the model into one ONNX graph). An AMP is valid only if the ONNX
graph reproduces native outputs on a sample batch (parity gate). Ensembles
export as a declared chain of member graphs with the combination rule in
the manifest (rule 5). Export failure never kills a run — the package
ships native/ only with deployable:false (rules 6-7).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

# Parity policy — bounded row-flip rate, not max/p99: float32 arithmetic in
# the fused graph flips a small fraction of rows across tree-leaf boundaries
# (HistGB thresholds are quantile-dense, so ~1-2% flips are structural, each
# a full leaf-value jump). Gate: >=98% of rows match tightly AND labels agree
# almost everywhere; per-row extremes are recorded but do not gate.
# Primary gate: FUNCTIONAL equivalence — labels agree and the deployment-
# relevant metric is unchanged (measured: housing HistGB had 30% row-level
# drift but d_r2=0.0004; stellar 100% label agreement, d_f1=0.0).
METRIC_DELTA_MAX = 2e-3
LABEL_AGREEMENT_MIN = 0.995
ANOMALY_AGREEMENT_MIN = 0.95  # threshold-based ±1 flags flip near the boundary
# Fallback gate when no labels are available: bounded row-level drift.
PROBA_ATOL = 2e-2
REGRESSION_RTOL = 1e-2
MATCH_FRACTION_MIN = 0.98
# Pin both the core opset and ai.onnx.ml (tree ensembles): skl2onnx's tree
# converter targets ml opset 3 attribute layout.
TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}


def _onnx_bool_shim() -> None:
    """skl2onnx 1.20 emits Python/numpy bools inside int-list node attributes
    (tree ensembles); onnx.helper with numpy>=2 rejects them. Coerce to int
    at attribute creation. Remove when skl2onnx ships a fix upstream."""
    from onnx import helper

    if getattr(helper, "_atom_bool_shim", False):
        return
    orig = helper.make_attribute

    def patched(key, value, *args, **kwargs):
        if isinstance(value, (list, tuple, np.ndarray)) and len(value):
            vals = list(value)
            if any(isinstance(v, (bool, np.bool_)) for v in vals) and all(
                isinstance(v, (bool, np.bool_, int, np.integer)) for v in vals
            ):
                value = [int(v) for v in vals]
        return orig(key, value, *args, **kwargs)

    helper.make_attribute = patched
    helper._atom_bool_shim = True


def _sklearn_pipeline(fitted) -> object:
    """Rebuild a fitted sklearn Pipeline from a FittedPipeline (fused graph)."""
    from sklearn.pipeline import Pipeline

    steps = []
    for i, (module, artifacts) in enumerate(fitted.pre_stages):
        transformer = artifacts.get("transformer")
        if transformer is not None:
            steps.append((f"pre{i}_{module.declares().name}", transformer))
    steps.append(("model", fitted.method_artifacts["model"]))
    return Pipeline(steps)


_boosted_registered = False


def _register_boosted_converters() -> None:
    """Teach skl2onnx about XGBClassifier / LGBMClassifier (converters ship in
    onnxmltools, the `[boosted]` extra). Without this a pipeline ending in one
    of them cannot convert and the model is never deployable. Idempotent; a
    missing library just leaves that model native-only."""
    global _boosted_registered
    if _boosted_registered:
        return
    _boosted_registered = True
    try:
        from skl2onnx import update_registered_converter
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes as shapes,
        )
    except ImportError:
        return
    options = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
    try:
        from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
        from xgboost import XGBClassifier

        update_registered_converter(XGBClassifier, "XGBoostXGBClassifier", shapes,
                                    convert_xgboost, options=options)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm

        update_registered_converter(LGBMClassifier, "LightGbmLGBMClassifier", shapes,
                                    convert_lightgbm, options=options)
    except ImportError:
        pass


def _member_classes(candidate) -> list[str] | None:
    """Label order of one member's probability columns (None: not a classifier)."""
    artifacts = getattr(candidate, "method_artifacts", {}) or {}
    classes = artifacts.get("classes")
    if classes is None:
        classes = getattr(artifacts.get("model"), "classes_", None)
    return None if classes is None else [str(c) for c in classes]


def _decode_int_labels(onnx_bytes: bytes, classes: list[str]) -> tuple[bytes, bool]:
    """A model trained on encoded labels 0..K-1 (xgboost) emits integer labels;
    append Gather(classes, label) so the graph outputs the real string labels,
    like every other ATOM classifier graph."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load_from_string(onnx_bytes)
    graph = model.graph
    label = graph.output[0]
    if label.type.tensor_type.elem_type != TensorProto.INT64:
        return onnx_bytes, False
    raw = label.name + "_atomint"
    for node in graph.node:
        node.output[:] = [raw if o == label.name else o for o in node.output]
    graph.initializer.append(
        helper.make_tensor("atom_label_classes", TensorProto.STRING, [len(classes)],
                           [c.encode() for c in classes]))
    graph.node.append(helper.make_node("Gather", ["atom_label_classes", raw], [label.name],
                                       name="atom_decode_label"))
    label.type.tensor_type.elem_type = TensorProto.STRING
    return model.SerializeToString(), True


def _convert(pipeline, n_features: int) -> bytes:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.base import is_classifier

    _onnx_bool_shim()
    _register_boosted_converters()

    model = pipeline.steps[-1][1]
    # zipmap is a CLASSIFIER converter option; a clusterer with predict_proba
    # (GaussianMixture) rejects it and would fail to convert at all.
    wants_zipmap = is_classifier(model) and hasattr(model, "predict_proba")
    onx = to_onnx(
        pipeline,
        initial_types=[("X", FloatTensorType([None, n_features]))],
        options={id(model): {"zipmap": False}} if wants_zipmap else None,
        target_opset=TARGET_OPSET,
    )
    return onx.SerializeToString()


def _flatten_label(onnx_bytes: bytes, X32: np.ndarray) -> tuple[bytes, bool]:
    """Some skl2onnx converters emit the per-row label as a 2-D tensor — (1, n)
    for QDA, (n, 1) for IsolationForest. Compared with the native (n,) labels
    that either raises or silently BROADCASTS into an n x n agreement matrix
    (a 5%-contamination detector then measures ~0.90 agreement and is wrongly
    marked non-deployable). Append Reshape([-1]) so every graph's label output
    is a flat (n,) vector."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    label_value = np.asarray(sess.run(None, {"X": X32})[0])
    if label_value.ndim == 1 or label_value.size != len(X32):
        return onnx_bytes, False
    model = onnx.load_from_string(onnx_bytes)
    graph = model.graph
    label = graph.output[0]
    raw = label.name + "_atomnd"
    for node in graph.node:
        node.output[:] = [raw if o == label.name else o for o in node.output]
    graph.initializer.append(helper.make_tensor("atom_flat_shape", TensorProto.INT64, [1], [-1]))
    graph.node.append(helper.make_node("Reshape", [raw, "atom_flat_shape"], [label.name],
                                       name="atom_flatten_label"))
    label.type.CopyFrom(helper.make_tensor_type_proto(label.type.tensor_type.elem_type, [None]))
    return model.SerializeToString(), True


def _fix_binary_tree_proba(onnx_bytes: bytes, X32: np.ndarray, classes) -> tuple[bytes, bool]:
    """skl2onnx 1.20 bug: binary tree classifiers (RF/DT) with zipmap=False
    emit probabilities [-p, p] instead of [1-p, p], and the label output is
    argmax of those broken scores. Detect empirically on a sample batch and
    repair the graph: proba += [1, 0]; label = Gather(classes, ArgMax(proba)).
    The parity gate afterwards remains the final arbiter."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"X": X32})
    if len(outs) < 2:
        return onnx_bytes, False
    P = np.asarray(outs[1])
    broken = (P.ndim == 2 and P.shape[1] == 2 and (P < -1e-6).any()
              and np.allclose(P[:, 0], -P[:, 1], atol=1e-4))
    if not broken:
        return onnx_bytes, False

    model = onnx.load_from_string(onnx_bytes)
    graph = model.graph
    out_names = [o.name for o in graph.output]
    label_out, proba_out = out_names[0], out_names[1]
    for node in graph.node:  # detach original outputs
        node.output[:] = [
            (o + "_atomraw") if o in (label_out, proba_out) else o for o in node.output
        ]
    graph.initializer.append(
        helper.make_tensor("atom_fix_ones", TensorProto.FLOAT, [2], [1.0, 0.0]))
    classes_str = [str(c) for c in classes]
    graph.initializer.append(
        helper.make_tensor("atom_fix_classes", TensorProto.STRING, [len(classes_str)],
                           [c.encode() for c in classes_str]))
    graph.node.extend([
        helper.make_node("Add", [proba_out + "_atomraw", "atom_fix_ones"], [proba_out],
                         name="atom_fix_proba"),
        helper.make_node("ArgMax", [proba_out], ["atom_fix_argmax"], axis=1, keepdims=0,
                         name="atom_fix_argmax"),
        helper.make_node("Gather", ["atom_fix_classes", "atom_fix_argmax"], [label_out],
                         name="atom_fix_label"),
    ])
    # label output dtype is now string regardless of original
    graph.output[0].type.tensor_type.elem_type = TensorProto.STRING
    return model.SerializeToString(), True


def _fix_histgb_thresholds(onnx_bytes: bytes, sk_model) -> tuple[bytes, bool]:
    """skl2onnx encodes HistGradientBoosting float64 split thresholds by
    round-to-NEAREST float32; correct semantics for float32 inputs under
    BRANCH_LEQ (x <= t) needs the LARGEST float32 <= t64 (floor rounding).
    Quantile-dense thresholds make wrong-direction rounding flip 10-30% of
    rows (measured on california-housing). Rewrite nodes_values from the
    model's own float64 thresholds. Parity re-checks afterwards."""
    if not type(sk_model).__name__.startswith("HistGradientBoosting"):
        return onnx_bytes, False
    import onnx
    from onnx import helper

    def floor32(t) -> float:
        # NB: keep the comparison in float64 — under NumPy 2 (NEP 50),
        # np.float32 vs python-float compares in float32 and never fires.
        t64 = np.float64(t)
        f = np.float32(t64)
        return float(np.nextafter(f, np.float32(-np.inf))) if np.float64(f) > t64 else float(f)

    # (treeid, nodeid) -> floor-rounded threshold, flattening predictors in
    # converter order (per boosting round, then per class-tree within round)
    thresholds: dict[tuple[int, int], float] = {}
    tree_id = 0
    for round_predictors in sk_model._predictors:
        for predictor in round_predictors:
            for node_id, nd in enumerate(predictor.nodes):
                if not nd["is_leaf"]:
                    thresholds[(tree_id, node_id)] = floor32(nd["num_threshold"])
            tree_id += 1

    model = onnx.load_from_string(onnx_bytes)
    changed = False
    for node in model.graph.node:
        if node.op_type not in ("TreeEnsembleRegressor", "TreeEnsembleClassifier"):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        tids, nids = attrs["nodes_treeids"], attrs["nodes_nodeids"]
        modes, values = attrs["nodes_modes"], list(attrs["nodes_values"])
        node_changed = False
        for i in range(len(values)):
            mode = modes[i].decode() if isinstance(modes[i], bytes) else modes[i]
            if mode == "BRANCH_LEQ" and (tids[i], nids[i]) in thresholds:
                new_val = thresholds[(tids[i], nids[i])]
                if new_val != values[i]:
                    values[i] = new_val
                    node_changed = True
        if not node_changed:  # nothing to rewrite in this tree — leave it untouched
            continue
        attrs["nodes_values"] = values
        new_node = helper.make_node(node.op_type, list(node.input), list(node.output),
                                    name=node.name, domain=node.domain, **attrs)
        node.CopyFrom(new_node)
        changed = True
    return (model.SerializeToString(), True) if changed else (onnx_bytes, False)


def _parity(onnx_bytes: bytes, pipeline, X: np.ndarray, is_classifier: bool,
            agreement_min: float | None = None, sample_y=None,
            label_classes: list[str] | None = None) -> dict[str, Any]:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    X32 = X.astype(np.float32)
    # native reference gets the float64 upcast of the SAME values: identical
    # numerics, and sklearn kernels (e.g. KMeans) require dtype-matched input
    X64 = X32.astype(np.float64)
    outs = sess.run(None, {"X": X32})
    if is_classifier:
        native_pred = pipeline.predict(X64)
        if label_classes is not None:  # label-encoded model: decode 0..K-1
            native_pred = np.asarray(label_classes, dtype=object)[native_pred.astype(int)]
        native_pred = native_pred.astype(str).ravel()
        onnx_pred = np.asarray(outs[0]).astype(str).ravel()  # never broadcast
        agreement = float(np.mean(native_pred == onnx_pred))
        report = {"label_agreement": agreement}
        min_agreement = LABEL_AGREEMENT_MIN if agreement_min is None else agreement_min
        if hasattr(pipeline, "predict_proba") and len(outs) > 1:
            diff = np.abs(pipeline.predict_proba(X64) - outs[1]).max(axis=1)
            report["proba_match_fraction"] = float(np.mean(diff <= PROBA_ATOL))
            report["proba_max_diff"] = float(diff.max())  # recorded, not gating
        if sample_y is not None:  # metric equivalence: the deployment gate
            from sklearn.metrics import f1_score

            y = np.asarray(sample_y).astype(str)
            d = abs(f1_score(y, native_pred, average="macro")
                    - f1_score(y, onnx_pred, average="macro"))
            report["metric_delta_f1_macro"] = float(d)
            # metric equivalence is primary; the agreement floor exists to
            # catch systematic corruption (label inversion measures ~0.2-0.5),
            # not boundary noise (0.98-0.999 on dense tree ensembles)
            floor = agreement_min if agreement_min is not None else 0.98
            report["pass"] = agreement >= floor and d <= METRIC_DELTA_MAX
        elif "proba_match_fraction" in report:
            report["pass"] = (agreement >= min_agreement
                              and report["proba_match_fraction"] >= MATCH_FRACTION_MIN)
        else:
            report["pass"] = agreement >= min_agreement
        return report
    native = pipeline.predict(X64).ravel()
    onnx_out = np.asarray(outs[0]).ravel()
    rel = np.abs(native - onnx_out) / np.maximum(np.abs(native), 1e-6)
    report = {"rel_match_fraction": float(np.mean(rel <= REGRESSION_RTOL)),
              "rel_max_diff": float(rel.max())}  # recorded, not gating
    if sample_y is not None:
        from sklearn.metrics import r2_score

        y = np.asarray(sample_y, dtype=float)
        d = abs(r2_score(y, native) - r2_score(y, onnx_out))
        report["metric_delta_r2"] = float(d)
        report["pass"] = d <= METRIC_DELTA_MAX
    else:
        report["pass"] = report["rel_match_fraction"] >= MATCH_FRACTION_MIN
    return report


def _torch_net(candidate):
    """The torch nn.Module of a self-preprocessing deep pipeline, or None."""
    net = getattr(candidate, "method_artifacts", {}).get("net")
    if net is None:
        return None
    try:
        from torch import nn
    except ImportError:
        return None
    return net if isinstance(net, nn.Module) else None


def _export_torch(net, n_features: int) -> bytes:
    """Export a self-contained deep net (raw features -> proba) to ONNX via the
    legacy exporter (the dynamo path needs onnxscript)."""
    import io

    import torch

    net.eval()
    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    buf = io.BytesIO()
    torch.onnx.export(net, dummy, buf, input_names=["X"], output_names=["probabilities"],
                      dynamic_axes={"X": {0: "n"}, "probabilities": {0: "n"}},
                      opset_version=17, dynamo=False)
    return buf.getvalue()


def _parity_torch(onnx_bytes, fitted, X, classes, agreement_min, sample_y) -> dict:
    """Native (torch) vs ONNX for a deep classifier: the graph outputs proba,
    labels are argmax(proba) mapped through `classes`."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    onnx_proba = np.asarray(sess.run(None, {"X": X.astype(np.float32)})[0])
    onnx_pred = np.array([classes[i] for i in onnx_proba.argmax(axis=1)]).astype(str)
    native = fitted.predict(X.astype(np.float64))
    native_pred = np.asarray(native["pred"]).astype(str)
    agreement = float(np.mean(native_pred == onnx_pred))
    report = {"label_agreement": agreement}
    if native.get("proba") is not None:
        diff = np.abs(np.asarray(native["proba"]) - onnx_proba).max(axis=1)
        report["proba_match_fraction"] = float(np.mean(diff <= PROBA_ATOL))
        report["proba_max_diff"] = float(diff.max())
    floor = agreement_min if agreement_min is not None else 0.98
    if sample_y is not None:
        from sklearn.metrics import f1_score

        yy = np.asarray(sample_y).astype(str)
        d = abs(f1_score(yy, native_pred, average="macro")
                - f1_score(yy, onnx_pred, average="macro"))
        report["metric_delta_f1_macro"] = float(d)
        report["pass"] = agreement >= floor and d <= METRIC_DELTA_MAX
    else:
        report["pass"] = agreement >= floor
    return report


def export_amp(
    run_dir: Path,
    task: dict[str, Any],
    candidates: list,  # FittedPipeline, index-aligned with ensemble members
    ensemble_members: list[int] | None,
    classes: list[str] | None,
    features: list[str],
    sample_X: np.ndarray,
    lineage: dict[str, Any],
    is_classifier: bool,
    agreement_min: float | None = None,
    sample_y=None,
    should_stop=None,  # callable -> True when the run budget is exhausted
) -> dict[str, Any]:
    """Write model/ + manifest.json into run_dir. Returns the manifest."""
    model_dir = run_dir / "model"
    model_dir.mkdir(exist_ok=True)
    for stale in model_dir.glob("*.onnx"):  # clear orphans from a prior export attempt
        stale.unlink()
    member_ids = sorted(set(ensemble_members)) if ensemble_members else [0]

    graphs, parities, deployable = [], [], True
    torch_export = False  # deep graphs output probabilities only (label = argmax)
    for idx in member_ids:
        name = "pipeline.onnx" if len(member_ids) == 1 else f"member_{idx}.onnx"
        if should_stop is not None and graphs and should_stop():
            # ONNX conversion of large ensembles is expensive; past the
            # budget we stop converting further members and say so.
            deployable = False
            parities.append({"graph": name, "pass": False, "skipped": "budget"})
            continue
        try:
            net = _torch_net(candidates[idx])
            if net is not None:  # deep tier: torch -> ONNX (self-contained graph)
                if len(member_ids) > 1:  # deep model inside an ensemble: not yet fused
                    deployable = False
                    parities.append({"graph": name, "pass": False,
                                     "skipped": "torch-in-ensemble"})
                    continue
                # a single deep model is proba-only regardless of export outcome,
                # so fix the signature now — a later raise still labels it right.
                torch_export = True
                onnx_bytes = _export_torch(net, len(features))
                parity = _parity_torch(onnx_bytes, candidates[idx], sample_X, classes,
                                       agreement_min, sample_y)
                parity["graph_repair"] = "torch-onnx"
                parities.append({"graph": name, **parity})
                if not parity["pass"]:
                    deployable = False
                (model_dir / name).write_bytes(onnx_bytes)
                graphs.append({"file": f"model/{name}", "member": idx,
                               "classes": _member_classes(candidates[idx]),
                               "sha256": "sha256:" + hashlib.sha256(onnx_bytes).hexdigest()})
                continue
            pipeline = _sklearn_pipeline(candidates[idx])
            onnx_bytes = _convert(pipeline, len(features))
            onnx_bytes, thr_fixed = _fix_histgb_thresholds(onnx_bytes, pipeline.steps[-1][1])
            # label-encoded models (xgboost) carry the real labels as an artifact
            encoded = candidates[idx].method_artifacts.get("classes")
            model_classes = (encoded if encoded is not None
                             else getattr(pipeline.steps[-1][1], "classes_", None))
            fixed = decoded = False
            if is_classifier and model_classes is not None and len(model_classes) == 2:
                onnx_bytes, fixed = _fix_binary_tree_proba(
                    onnx_bytes, sample_X.astype(np.float32), model_classes)
            if is_classifier and encoded is not None and not fixed:
                onnx_bytes, decoded = _decode_int_labels(onnx_bytes, list(encoded))
            flattened = False
            if is_classifier:  # labels (class / cluster / +-1 flag) must be (n,)
                onnx_bytes, flattened = _flatten_label(onnx_bytes, sample_X.astype(np.float32))
            parity = _parity(onnx_bytes, pipeline, sample_X, is_classifier,
                             agreement_min=agreement_min, sample_y=sample_y,
                             label_classes=list(encoded) if encoded is not None else None)
            repairs = (["binary-tree-proba"] if fixed else []) + (
                ["histgb-threshold-rounding"] if thr_fixed else []) + (
                ["int-label-decode"] if decoded else []) + (
                ["label-flatten"] if flattened else [])
            if repairs:
                parity["graph_repair"] = ",".join(repairs)
            parities.append({"graph": name, **parity})
            if not parity["pass"]:
                deployable = False
            (model_dir / name).write_bytes(onnx_bytes)
            graphs.append({
                "file": f"model/{name}", "member": idx,
                # label order of THIS graph's probability columns; equals
                # signature.label_map unless a member never saw some class
                "classes": _member_classes(candidates[idx]) if is_classifier else None,
                "sha256": "sha256:" + hashlib.sha256(onnx_bytes).hexdigest(),
            })
        except Exception as exc:  # rule 6-7: non-exportable -> native only
            deployable = False
            parities.append({"graph": name, "pass": False, "error": str(exc)[:300]})

    manifest = {
        "manifest_version": "atom-model-v1",
        "task": task,
        "signature": {
            "input": {"name": "X", "dtype": "float32", "shape": [None, len(features)],
                      "features": features},
            "outputs": (["probabilities"] if torch_export
                        else ["label", "probabilities"] if is_classifier else ["prediction"]),
            "label_map": classes,
        },
        "combination": (
            {"type": "mean_proba" if is_classifier else "mean",
             "members": ensemble_members} if ensemble_members else None
        ),
        "graphs": graphs,
        "parity": parities,
        "deployable": deployable and len(graphs) == len(member_ids),
        "opset": TARGET_OPSET,
        "lineage": lineage,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (run_dir / "README.md").write_text(
        f"# ATOM Model Package — {lineage.get('dataset_name', '')}\n\n"
        f"Deployable: {manifest['deployable']} · graphs: {len(graphs)} · "
        f"see manifest.json for signature, parity report, and lineage.\n"
    )
    return manifest
