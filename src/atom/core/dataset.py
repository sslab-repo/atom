"""Tabular dataset loading: DatasetPackage split -> numeric matrix.

M2 scope: numeric features only. String-typed columns (identifiers, IPs,
timestamps, free text) are dropped with a recorded reason; categorical
encoding arrives with the encode preprocessing modules (M5). Missing values
and infinities become NaN — the impute module owns them downstream.

Row bounding spreads reads across the whole parquet file (every batch
contributes proportionally) so ordered-by-source-file packages, like
CIC-IDS-2017, don't yield a single-day sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from atom.core.ingest.profiler import (
    Fingerprint,
    column_to_pylist,
    datetime_features,
    datetime_parts,
    is_missing,
    parse_numeric,
)
from atom.data.package import DatasetPackage


@dataclass
class TabularMatrix:
    X: np.ndarray  # (n, d) float64, NaN = missing
    y: np.ndarray | None  # object (classification) or float64 (regression)
    features: list[str]
    dropped: dict[str, str] = field(default_factory=dict)  # column -> reason
    unlabeled_dropped: int = 0  # rows removed because the target was missing
    seq_shape: tuple[int, int] | None = None  # (channels, length) for raw sequences

    @property
    def n(self) -> int:
        return self.X.shape[0]


def _to_float(v, decimal_comma: bool = False) -> float:
    """Loader-side numeric read: the same parser the profiler voted with, so
    a column typed numeric is read numeric (NaN for the coerced stragglers)."""
    f = parse_numeric(v, decimal_comma=decimal_comma)
    return math.nan if f is None else f


MAX_ONEHOT_COLUMNS = 256


def select_features(
    fp: Fingerprint, target: str | None
) -> tuple[list[str], dict[str, list[str]], dict[str, str], dict[str, str]]:
    """(numeric_features, {categorical: vocabulary}, dropped, {datetime: format}).

    Categorical vocabularies come from the fingerprint, which profiles the
    TRAIN split only — one-hot expansion against them is leak-free. Total
    expanded width is capped; overflow columns are dropped with a reason."""
    roles = fp.roles
    ignore = set(roles.get("ignore") or [])
    id_col = roles.get("id")
    features, categorical, dropped, datetimes = [], {}, {}, {}
    budget = MAX_ONEHOT_COLUMNS
    for col in fp.columns:
        if col.name == target:
            continue
        if col.name == id_col:
            dropped[col.name] = "id"
        elif col.name in ignore:
            dropped[col.name] = "role:ignore"
        elif col.dtype == "datetime":
            datetimes[col.name] = col.datetime_format
        elif col.dtype == "string":
            if col.categories and len(col.categories) <= budget:
                categorical[col.name] = col.categories
                budget -= len(col.categories)
            elif col.categories:
                dropped[col.name] = "one-hot budget exceeded"
            else:
                dropped[col.name] = "high-cardinality string"
        else:
            features.append(col.name)
    return features, categorical, dropped, datetimes


def load_matrix(
    pkg: DatasetPackage,
    fp: Fingerprint,
    split: str,
    target: str | None,
    max_rows: int | None = None,
    seed: int = 0,
) -> TabularMatrix:
    import pyarrow.parquet as pq

    features, categorical, dropped, datetimes = select_features(fp, target)
    onehot_names = [f"{c}={v}" for c, vocab in categorical.items() for v in vocab]
    dt_specs = {c: (fmt, datetime_parts(fmt)) for c, fmt in datetimes.items()}
    datetime_names = [f"{c}__{p}" for c, (_f, parts) in dt_specs.items() for p in parts]
    columns = (features + list(categorical) + list(datetimes)
               + ([target] if target else []))
    comma_cols = {c.name for c in fp.columns if getattr(c, "decimal_comma", False)}
    member = pkg.processed_member(split)

    with pkg.source.open(member) as fh:
        pf = pq.ParquetFile(fh)
        # pyarrow silently ignores unknown column names, and a missing column
        # then resolves to index -1 (= the LAST column) below — so a mistyped
        # target would train on some other column. Refuse instead.
        present = set(pf.schema_arrow.names)
        absent = [c for c in columns if c not in present]
        if absent:
            what = "target column" if target in absent else "column(s)"
            raise ValueError(f"{what} {', '.join(repr(c) for c in absent)} not in {member} "
                             f"(has: {', '.join(sorted(present)[:20])})")
        total = pf.metadata.num_rows
        take_frac = 1.0 if not max_rows else min(1.0, max_rows / max(total, 1))
        rng = np.random.default_rng(seed)
        chunks = []
        for batch in pf.iter_batches(batch_size=65536, columns=columns):
            if take_frac >= 1.0:
                chunks.append(batch)
                continue
            k = round(batch.num_rows * take_frac)
            if k <= 0:
                continue
            idx = np.sort(rng.choice(batch.num_rows, size=k, replace=False))
            chunks.append(batch.take(idx))

    n = sum(c.num_rows for c in chunks)
    X = np.empty((n, len(features) + len(onehot_names) + len(datetime_names)),
                 dtype=np.float64)
    for j, name in enumerate(features):
        pos = 0
        for chunk in chunks:
            col = chunk.column(chunk.schema.get_field_index(name))
            if str(col.type) in ("double", "float", "int64", "int32"):
                arr = col.to_numpy(zero_copy_only=False).astype(np.float64)
                arr[~np.isfinite(arr)] = np.nan
            else:
                dc = name in comma_cols
                arr = np.array([_to_float(v, dc) for v in column_to_pylist(col)],
                               dtype=np.float64)
            X[pos : pos + len(arr), j] = arr
            pos += len(arr)
    j = len(features)
    for cname, vocab in categorical.items():
        index = {v: i for i, v in enumerate(vocab)}
        pos = 0
        for chunk in chunks:
            col = chunk.column(chunk.schema.get_field_index(cname))
            vals = ["" if v is None else str(v).strip() for v in column_to_pylist(col)]
            block = np.zeros((len(vals), len(vocab)), dtype=np.float64)
            for r, v in enumerate(vals):
                i = index.get(v)
                if i is not None:
                    block[r, i] = 1.0
                # unseen/missing category -> all-zeros row (leak-free default)
            X[pos : pos + len(vals), j : j + len(vocab)] = block
            pos += len(vals)
        j += len(vocab)
    for cname, (fmt, parts) in dt_specs.items():
        pos = 0
        for chunk in chunks:
            col = chunk.column(chunk.schema.get_field_index(cname))
            vals = column_to_pylist(col)
            colmap = datetime_features(vals, fmt)
            block = np.column_stack([colmap[p] for p in parts])
            X[pos : pos + len(vals), j : j + len(parts)] = block
            pos += len(vals)
        j += len(parts)

    y = None
    unlabeled = 0
    if target:
        target_comma = target in comma_cols
        parts = []
        for chunk in chunks:
            col = chunk.column(chunk.schema.get_field_index(target))
            for v in column_to_pylist(col):
                s = "" if v is None else str(v).strip()
                parts.append(s.replace(",", ".") if target_comma and s else s)
        y = np.array(parts, dtype=object)
        labeled = np.array([not is_missing(v) for v in y], dtype=bool)
        if not labeled.all():  # missing target: unusable for fit or scoring
            unlabeled = int((~labeled).sum())
            X, y = X[labeled], y[labeled]

    return TabularMatrix(X=X, y=y, features=features + onehot_names + datetime_names,
                         dropped=dropped, unlabeled_dropped=unlabeled)
