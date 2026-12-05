"""Stable seed methods: classification + regression (sklearn; xgboost/lightgbm
register themselves only when importable).

Contract mapping: FIT trains (data={"X","y"}, config, fidelity already applied
upstream) -> artifacts{"model", "classes"?}; SCORE predicts (data={"X"}) ->
outputs{"pred", "proba"?, "classes"?}. Classifiers always report "classes"
(the label order of their proba columns); "proba" only when they have one.
"""

from __future__ import annotations

import numpy as np

from atom.contract import (
    Declaration,
    Modality,
    Module,
    ModuleKind,
    Operation,
    Parameter,
    ResourceHints,
    RunContext,
    RunResult,
    SearchSpace,
    TaskFamily,
    UnsupportedOperation,
)
from atom.registries import register

_TAB = frozenset({Modality.TABULAR})
_FIDELITY = (0.1, 0.33, 1.0)  # row-subsample ladder


class _Supervised(Module):
    FAMILY: TaskFamily
    NAME: str
    CATEGORY: str
    #: Libraries that demand integer labels 0..K-1 (xgboost): ATOM encodes the
    #: string labels at FIT, keeps the class list as an artifact, and decodes
    #: at SCORE — so every classifier speaks the same string labels.
    ENCODE_LABELS = False
    #: cost ~ fidelity ** COST_EXPONENT (see ResourceHints.cost_exponent)
    COST_EXPONENT = 1.0

    def declares(self) -> Declaration:
        return Declaration(
            name=self.NAME, version="1.0", kind=ModuleKind.METHOD,
            task_families=frozenset({self.FAMILY}), modalities=_TAB,
            category=self.CATEGORY, exportable=True,
        )

    def hints(self) -> ResourceHints:
        return ResourceHints(cpu=1, fidelity_levels=_FIDELITY,
                             cost_exponent=self.COST_EXPONENT)

    def _build(self, config, seed):
        raise NotImplementedError

    def run(self, ctx: RunContext) -> RunResult:
        if ctx.operation is Operation.FIT:
            model = self._build(ctx.config, seed=int(ctx.config.get("_seed", 0)))
            fit_kwargs = {}
            y = ctx.data["y"]
            artifacts = {}
            if self.ENCODE_LABELS and self.FAMILY is TaskFamily.CLASSIFICATION:
                classes, y = np.unique(np.asarray(y).astype(str), return_inverse=True)
                artifacts["classes"] = [str(c) for c in classes]
            # Class balancing is a per-classifier search dimension: sample_weight
            # works uniformly across every sklearn classifier (incl. HistGB,
            # which has no class_weight ctor arg), and only reweights training —
            # the exported graph is unchanged. The search keeps it only when it
            # wins on the task metric (decisive for macro-F1 on imbalanced
            # multiclass; neutral otherwise).
            if (self.FAMILY is TaskFamily.CLASSIFICATION
                    and ctx.config.get("class_balance") == "balanced"):
                from sklearn.utils.class_weight import compute_sample_weight

                fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y)
            model.fit(ctx.data["X"], y, **fit_kwargs)
            return RunResult(artifacts={"model": model, **artifacts})
        if ctx.operation is Operation.SCORE:
            model = ctx.artifacts["model"]
            out = {"pred": model.predict(ctx.data["X"])}
            if self.FAMILY is TaskFamily.CLASSIFICATION:
                encoded = ctx.artifacts.get("classes")
                if encoded is not None:  # decode 0..K-1 back to the string labels
                    out["pred"] = np.asarray(encoded, dtype=object)[
                        np.asarray(out["pred"]).astype(int)]
                classes = encoded if encoded is not None else getattr(model, "classes_", None)
                if classes is not None:
                    out["classes"] = list(classes)
                if hasattr(model, "predict_proba"):
                    out["proba"] = model.predict_proba(ctx.data["X"])
            return RunResult(outputs=out)
        raise UnsupportedOperation(ctx.operation)


# --- classification -------------------------------------------------------

@register
class LogisticRegressionM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "logistic-regression", "linear"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("C", "log_float", (1e-3, 1e2), 1.0),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=config.get("C", 1.0), max_iter=2000, random_state=seed)


@register
class DecisionTreeM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "decision-tree", "tree"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("max_depth", "int", (3, 30), 12),
            Parameter("min_samples_leaf", "int", (1, 50), 5),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(
            max_depth=config.get("max_depth"), min_samples_leaf=config.get("min_samples_leaf", 5),
            random_state=seed)


@register
class RandomForestM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "random-forest", "ensemble-bagging"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("n_estimators", "int", (50, 300), 100),
            Parameter("max_depth", "int", (5, 40), 20),
            Parameter("min_samples_leaf", "int", (1, 20), 2),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=config.get("n_estimators", 100), max_depth=config.get("max_depth"),
            min_samples_leaf=config.get("min_samples_leaf", 2), n_jobs=-1, random_state=seed)


@register
class HistGBClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "hist-gradient-boosting", "ensemble-boosting"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("learning_rate", "log_float", (0.01, 0.5), 0.1),
            Parameter("max_iter", "int", (50, 400), 150),
            Parameter("max_leaf_nodes", "int", (15, 127), 31),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            learning_rate=config.get("learning_rate", 0.1), max_iter=config.get("max_iter", 150),
            max_leaf_nodes=config.get("max_leaf_nodes", 31), random_state=seed,
            early_stopping=False)  # auto-ES stratified-splits; breaks on 1-member classes


@register
class MLPClassifierM(_Supervised):
    """Feed-forward neural network (multi-layer perceptron) — the deep-learning
    classifier for TABULAR data. Searched and compared head-to-head with the
    classical methods by `atom run`; exports to ONNX like the rest. (No
    class_balance dim: MLPClassifier.fit takes no sample_weight.)"""

    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "neural-net-mlp", "neural-network"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("hidden_layer_sizes", "categorical",
                      ("64", "128,64", "256,128", "256,128,64"), "128,64"),
            Parameter("alpha", "log_float", (1e-6, 1e-1), 1e-4),
            Parameter("learning_rate_init", "log_float", (1e-4, 1e-2), 1e-3),
        ))

    def _build(self, config, seed):
        from sklearn.neural_network import MLPClassifier

        hls = tuple(int(x) for x in str(config.get("hidden_layer_sizes", "128,64")).split(","))
        return MLPClassifier(
            hidden_layer_sizes=hls, alpha=config.get("alpha", 1e-4),
            learning_rate_init=config.get("learning_rate_init", 1e-3),
            max_iter=300, early_stopping=True, random_state=seed)


# --- more classical / DL classifiers (all export to ONNX) ------------------
# class_balance is included ONLY where the estimator's fit accepts sample_weight
# (KNN / LDA / QDA do not, so they omit it — the run() shell adds sample_weight
# only when class_balance == "balanced").

@register
class KNNClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "k-nearest-neighbors", "instance-based"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("n_neighbors", "int", (3, 50), 5),
            Parameter("weights", "categorical", ("uniform", "distance"), "uniform"),
        ))

    def _build(self, config, seed):
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=config.get("n_neighbors", 5),
                                    weights=config.get("weights", "uniform"), n_jobs=-1)


@register
class SVMClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "support-vector-machine", "kernel"
    COST_EXPONENT = 2.0  # kernel SVM training is ~quadratic in rows

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("C", "log_float", (1e-2, 1e2), 1.0),
            Parameter("gamma", "categorical", ("scale", "auto"), "scale"),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.svm import SVC

        return SVC(C=config.get("C", 1.0), gamma=config.get("gamma", "scale"),
                   kernel="rbf", probability=True, random_state=seed)


@register
class GaussianNBM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "gaussian-naive-bayes", "probabilistic"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("var_smoothing", "log_float", (1e-11, 1e-6), 1e-9),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.naive_bayes import GaussianNB

        return GaussianNB(var_smoothing=config.get("var_smoothing", 1e-9))


@register
class ExtraTreesM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "extra-trees", "ensemble-bagging"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("n_estimators", "int", (100, 400), 200),
            Parameter("max_depth", "int", (5, 40), 20),
            Parameter("min_samples_leaf", "int", (1, 20), 1),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(
            n_estimators=config.get("n_estimators", 200), max_depth=config.get("max_depth"),
            min_samples_leaf=config.get("min_samples_leaf", 1), n_jobs=-1, random_state=seed)


@register
class GradientBoostingM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "gradient-boosting", "ensemble-boosting"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("learning_rate", "log_float", (0.01, 0.5), 0.1),
            Parameter("n_estimators", "int", (50, 300), 100),
            Parameter("max_depth", "int", (2, 6), 3),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(
            learning_rate=config.get("learning_rate", 0.1),
            n_estimators=config.get("n_estimators", 100),
            max_depth=config.get("max_depth", 3), random_state=seed)


@register
class AdaBoostM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "adaboost", "ensemble-boosting"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("n_estimators", "int", (50, 300), 100),
            Parameter("learning_rate", "log_float", (0.1, 2.0), 1.0),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import AdaBoostClassifier

        return AdaBoostClassifier(
            n_estimators=config.get("n_estimators", 100),
            learning_rate=config.get("learning_rate", 1.0), random_state=seed)


@register
class SGDClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "sgd-classifier", "linear"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("alpha", "log_float", (1e-6, 1e-2), 1e-4),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.linear_model import SGDClassifier

        return SGDClassifier(loss="log_loss", alpha=config.get("alpha", 1e-4),
                             max_iter=1000, random_state=seed)  # log_loss => predict_proba


@register
class LDAClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = (TaskFamily.CLASSIFICATION,
                              "linear-discriminant-analysis", "discriminant")

    def space(self) -> SearchSpace:
        return SearchSpace((Parameter("solver", "categorical", ("svd", "lsqr"), "svd"),))

    def _build(self, config, seed):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        return LinearDiscriminantAnalysis(solver=config.get("solver", "svd"))


@register
class QDAClassifierM(_Supervised):
    FAMILY, NAME, CATEGORY = (TaskFamily.CLASSIFICATION,
                              "quadratic-discriminant-analysis", "discriminant")

    def space(self) -> SearchSpace:
        return SearchSpace((Parameter("reg_param", "float", (0.0, 1.0), 0.0),))

    def _build(self, config, seed):
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

        return QuadraticDiscriminantAnalysis(reg_param=config.get("reg_param", 0.0))


@register
class PerceptronM(_Supervised):
    """Classic single-layer perceptron (linear). Hard-label output (no
    predict_proba): scored on macro-F1/accuracy — for binary ROC-AUC tasks
    prefer sgd-classifier or logistic-regression, which output probabilities."""

    FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "perceptron", "linear"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("alpha", "log_float", (1e-6, 1e-2), 1e-4),
            Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
        ))

    def _build(self, config, seed):
        from sklearn.linear_model import Perceptron

        return Perceptron(alpha=config.get("alpha", 1e-4), max_iter=1000, random_state=seed)


# --- regression ------------------------------------------------------------

@register
class RidgeM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.REGRESSION, "ridge", "linear"

    def space(self) -> SearchSpace:
        return SearchSpace((Parameter("alpha", "log_float", (1e-3, 1e3), 1.0),))

    def _build(self, config, seed):
        from sklearn.linear_model import Ridge

        return Ridge(alpha=config.get("alpha", 1.0), random_state=seed)


@register
class RandomForestRegM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.REGRESSION, "random-forest-reg", "tree-ensemble"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("n_estimators", "int", (50, 300), 100),
            Parameter("max_depth", "int", (5, 40), 20),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=config.get("n_estimators", 100), max_depth=config.get("max_depth"),
            n_jobs=-1, random_state=seed)


@register
class HistGBRegressorM(_Supervised):
    FAMILY, NAME, CATEGORY = TaskFamily.REGRESSION, "hist-gradient-boosting-reg", "tree-ensemble"

    def space(self) -> SearchSpace:
        return SearchSpace((
            Parameter("learning_rate", "log_float", (0.01, 0.5), 0.1),
            Parameter("max_iter", "int", (50, 400), 150),
        ))

    def _build(self, config, seed):
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            learning_rate=config.get("learning_rate", 0.1), max_iter=config.get("max_iter", 150),
            random_state=seed)


# --- optional boosted libraries (drop-in if installed) ----------------------

try:  # pragma: no cover - depends on environment
    import xgboost  # noqa: F401

    @register
    class XGBoostM(_Supervised):
        FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "xgboost", "ensemble-boosting"
        ENCODE_LABELS = True  # XGBClassifier rejects string labels

        def space(self) -> SearchSpace:
            return SearchSpace((
                Parameter("learning_rate", "log_float", (0.01, 0.5), 0.1),
                Parameter("n_estimators", "int", (50, 400), 200),
                Parameter("max_depth", "int", (3, 12), 6),
                Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
            ))

        def _build(self, config, seed):
            from xgboost import XGBClassifier

            return XGBClassifier(
                learning_rate=config.get("learning_rate", 0.1),
                n_estimators=config.get("n_estimators", 200),
                max_depth=config.get("max_depth", 6), n_jobs=-1, random_state=seed)
except ImportError:
    pass


try:  # pragma: no cover - depends on environment
    import lightgbm  # noqa: F401

    @register
    class LightGBMM(_Supervised):
        FAMILY, NAME, CATEGORY = TaskFamily.CLASSIFICATION, "lightgbm", "ensemble-boosting"

        def space(self) -> SearchSpace:
            return SearchSpace((
                Parameter("learning_rate", "log_float", (0.01, 0.5), 0.1),
                Parameter("n_estimators", "int", (50, 400), 200),
                Parameter("num_leaves", "int", (15, 255), 31),
                Parameter("class_balance", "categorical", ("none", "balanced"), "none"),
            ))

        def _build(self, config, seed):
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                learning_rate=config.get("learning_rate", 0.1),
                n_estimators=config.get("n_estimators", 200),
                num_leaves=config.get("num_leaves", 31), n_jobs=-1,
                random_state=seed, verbose=-1)
except ImportError:
    pass
