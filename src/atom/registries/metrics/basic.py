"""Stable metric evaluators: classification + regression bundles.

Contract mapping: SCORE with data={"y_true", "pred", "proba"?, "classes"?}
returns RunResult.metrics (all metrics in the bundle; the TaskSpec names
the primary one).
"""

from __future__ import annotations

import numpy as np

from atom.contract import (
    Declaration,
    Modality,
    Module,
    ModuleKind,
    Operation,
    RunContext,
    RunResult,
    SearchSpace,
    TaskFamily,
    UnsupportedOperation,
)
from atom.registries import register

_ALL_MODALITIES = frozenset({Modality.MIXED})


class _MetricBundle(Module):
    def space(self) -> SearchSpace:
        return SearchSpace()

    def run(self, ctx: RunContext) -> RunResult:
        if ctx.operation is not Operation.SCORE:
            raise UnsupportedOperation(ctx.operation)
        return RunResult(metrics=self._compute(ctx.data))

    def _compute(self, data) -> dict[str, float]:
        raise NotImplementedError


#: Metrics where larger is better; used to orient search.
HIGHER_IS_BETTER = {
    "accuracy": True, "balanced_accuracy": True, "f1_macro": True, "roc_auc": True,
    "r2": True, "rmse": False, "mae": False,
    "silhouette": True, "davies_bouldin": False,
}


def metric_value(metric: str, oriented: float) -> float:
    """Undo the search orientation: scores are stored so that higher is always
    better (loss metrics negated); this returns the metric's own value. Not
    `abs()` — r2 and silhouette are higher-is-better and can be negative."""
    return oriented if HIGHER_IS_BETTER.get(metric, True) else -oriented


@register
class ClusteringMetrics(_MetricBundle):
    def declares(self) -> Declaration:
        return Declaration(
            name="clustering-basic", version="1.0", kind=ModuleKind.METRIC,
            task_families=frozenset({TaskFamily.CLUSTERING}),
            modalities=_ALL_MODALITIES, category="clustering",
        )

    def _compute(self, data) -> dict[str, float]:
        from sklearn import metrics as sk

        X, labels = data["X"], np.asarray(data["pred"])
        if len(set(labels.tolist())) < 2:
            return {"silhouette": -1.0, "davies_bouldin": float("inf")}
        sample = min(len(labels), 5000)
        idx = np.random.default_rng(0).choice(len(labels), size=sample, replace=False)
        return {
            "silhouette": float(sk.silhouette_score(X[idx], labels[idx])),
            "davies_bouldin": float(sk.davies_bouldin_score(X, labels)),
        }


@register
class ClassificationMetrics(_MetricBundle):
    def declares(self) -> Declaration:
        return Declaration(
            name="classification-basic", version="1.0", kind=ModuleKind.METRIC,
            task_families=frozenset({TaskFamily.CLASSIFICATION}),
            modalities=_ALL_MODALITIES, category="classification",
        )

    def _compute(self, data) -> dict[str, float]:
        from sklearn import metrics as sk

        y, pred = data["y_true"], data["pred"]
        out = {
            "accuracy": float(sk.accuracy_score(y, pred)),
            "balanced_accuracy": float(sk.balanced_accuracy_score(y, pred)),
            "f1_macro": float(sk.f1_score(y, pred, average="macro")),
        }
        # roc_auc is defined whenever the truth is binary. A model without
        # probabilities (perceptron) is ranked by its hard labels — the AUC of
        # a 0/1 score, i.e. balanced accuracy — so every method on a binary
        # task is compared on the SAME metric, never accuracy vs AUC.
        y_str = np.asarray(y).astype(str)
        truth = np.unique(y_str)
        if len(truth) == 2:
            proba, classes = data.get("proba"), data.get("classes")
            if (proba is not None and classes is not None and len(classes) == 2
                    and {str(c) for c in classes} == set(truth.tolist())):
                pos, score = str(classes[1]), np.asarray(proba, dtype=float)[:, 1]
            else:
                pos = str(truth[1])
                score = (np.asarray(pred).astype(str) == pos).astype(float)
            out["roc_auc"] = float(sk.roc_auc_score((y_str == pos).astype(int), score))
        return out


@register
class RegressionMetrics(_MetricBundle):
    def declares(self) -> Declaration:
        return Declaration(
            name="regression-basic", version="1.0", kind=ModuleKind.METRIC,
            task_families=frozenset({TaskFamily.REGRESSION}),
            modalities=_ALL_MODALITIES, category="regression",
        )

    def _compute(self, data) -> dict[str, float]:
        from sklearn import metrics as sk

        y = np.asarray(data["y_true"], dtype=float)
        pred = np.asarray(data["pred"], dtype=float)
        return {
            "rmse": float(np.sqrt(sk.mean_squared_error(y, pred))),
            "mae": float(sk.mean_absolute_error(y, pred)),
            "r2": float(sk.r2_score(y, pred)),
        }
