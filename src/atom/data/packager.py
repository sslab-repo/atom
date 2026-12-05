"""Packager v0: convert a loose CSV into a valid ATOM Dataset Package
(ADR-0003 — loose inputs are converted, not rejected).

Produces: manifest.json (atom-dataset-v1), raw/ (byte-exact copy),
processed/{train,val,test}.parquet (typed), splits/split_v1.json, README.md.
Split rule matches the reference package: seeded sha256 hash, 80/10/10.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import json
import shutil
from pathlib import Path

SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}  # default
SPLIT_SEED = 42
# Encoding probe: files below PROBE_WHOLE_BELOW are decoded in full, larger
# ones on their first PROBE_BYTES.
PROBE_WHOLE_BELOW = 64 << 20
PROBE_BYTES = 8 << 20


def resolve_split(spec: str | None, n_rows: int) -> tuple[dict[str, float], str]:
    """Turn a --split spec into (ratios, mode).

    spec: None -> default 80/10/10; "auto" -> size-based heuristic;
    "0.7/0.15/0.15" (or "70/15/15") -> custom train/val/test, normalized.
    A validation split is always kept — ATOM selects the model on it."""
    if spec is None:
        return dict(SPLIT_RATIOS), "default"
    if spec.strip().lower() == "auto":
        # more data -> a smaller test fraction still gives a reliable estimate;
        # less data -> keep val/test large enough to be stable.
        if n_rows < 1_000:
            r = (0.70, 0.15, 0.15)
        elif n_rows < 100_000:
            r = (0.80, 0.10, 0.10)
        else:
            r = (0.90, 0.05, 0.05)
        return {"train": r[0], "val": r[1], "test": r[2]}, f"auto(n={n_rows})"
    parts = spec.split("/")
    if len(parts) != 3:
        raise ValueError(
            f"--split must be TRAIN/VAL/TEST (e.g. 0.7/0.15/0.15) or 'auto', got {spec!r}")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"--split ratios must be numbers, got {spec!r}") from exc
    if any(v <= 0 for v in vals):
        raise ValueError("--split ratios must all be > 0 (a validation split is required)")
    total = sum(vals)
    return {"train": vals[0] / total, "val": vals[1] / total, "test": vals[2] / total}, "custom"


def _hash_split(sample_id: str, ratios: dict[str, float], seed: int = SPLIT_SEED) -> str:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    frac = int.from_bytes(digest[:8], "big") / 2**64
    if frac < ratios["train"]:
        return "train"
    if frac < ratios["train"] + ratios["val"]:
        return "val"
    return "test"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def open_text_tolerant(path: Path):
    """Open a text file as UTF-8, falling back to cp1252 (BUG-1: real-world
    CSVs like uciml/sms-spam are Latin-1/cp1252; never crash on encoding).

    UTF-8 is read as 'utf-8-sig' so an Excel byte-order mark never ends up in
    the first column name. Files >= 64 MB are probed on their first 8 MB with
    an INCREMENTAL decoder: a probe that ends mid-character is still valid
    UTF-8 (a plain decode() of the cut would misread it as cp1252)."""
    path = Path(path)
    whole = path.stat().st_size < PROBE_WHOLE_BELOW
    with path.open("rb") as fh:
        probe = fh.read() if whole else fh.read(PROBE_BYTES)
    try:
        codecs.getincrementaldecoder("utf-8")().decode(probe, final=whole)
        enc = "utf-8-sig"
    except UnicodeDecodeError:
        enc = "cp1252"
    return path.open("r", encoding=enc, errors="replace", newline="")


def _dedupe(names: list[str]) -> list[str]:
    used, out = set(), []
    for i, raw in enumerate(names):
        name = raw.strip() or f"column_{i + 1}"
        candidate, n = name, 2
        while candidate in used:
            candidate = f"{name}.{n}"
            n += 1
        used.add(candidate)
        out.append(candidate)
    return out


_INT64_MAX = 2**63 - 1


def _infer_arrow_type(values):
    """int64 -> float64 -> string over EVERY non-missing value of the column.

    The stored type must hold all of the column: typing from a sample (the
    first 1000 train rows) silently nulled any later value that did not fit —
    decimals in a column that started with integers, for example. A column
    with even one non-numeric cell is stored as string (lossless); the
    profiler then decides whether it is numeric-with-dirt or categorical."""
    import pyarrow as pa

    kind, seen = "int", False
    for v in values:
        s = v.strip()
        if s in ("", "NaN", "NA", "null"):
            continue
        seen = True
        if kind == "int":
            try:
                if abs(int(s)) <= _INT64_MAX:
                    continue
            except ValueError:
                pass
            kind = "float"
        try:
            float(s)
        except ValueError:
            return pa.string()
    if not seen:
        return pa.string()
    return pa.int64() if kind == "int" else pa.float64()


TABULAR_MODALITIES = ("tabular", "text", "timeseries")


def _resolve_test_last(spec, n_rows: int) -> int:
    """--test-last: a row count ('300') or a fraction of the file ('0.3')."""
    try:
        value = float(spec)
    except (TypeError, ValueError):
        raise ValueError(
            f"--test-last must be a row count or a fraction, got {spec!r}") from None
    if 0 < value < 1:
        return round(n_rows * value)
    if value >= 1 and value == int(value):
        return int(value)
    raise ValueError(
        f"--test-last must be a row count (>= 1) or a fraction in (0, 1), got {spec!r}")


def _read_test_csv(path: Path, columns: list[str]) -> list[list[str]]:
    """Rows of the --test CSV, re-ordered to the training file's column order.
    The two files must have the same columns (order may differ)."""
    with open_text_tolerant(path) as fh:
        reader = csv.reader(fh)
        header = _dedupe(next(reader, []))
        if sorted(header) != sorted(columns):
            missing = sorted(set(columns) - set(header))
            extra = sorted(set(header) - set(columns))
            raise ValueError(
                f"--test file {path.name} must have the same columns as the training CSV"
                + (f"; missing: {', '.join(missing)}" if missing else "")
                + (f"; unexpected: {', '.join(extra)}" if extra else ""))
        order = [header.index(c) for c in columns]
        return [[r[i] if i < len(r) else "" for i in order] for r in reader if r]


def pack_csv(
    csv_path: str | Path,
    out_dir: str | Path,
    name: str | None = None,
    target: str | None = None,
    id_column: str = "sample_id",
    split: str | None = None,
    modality: str = "tabular",
    source: dict | None = None,
    test_csv: str | Path | None = None,
    test_last: str | int | float | None = None,
) -> Path:
    """Build an ADP folder from one CSV. Returns the package root path.

    split: train/val/test ratios — None (default 80/10/10), 'auto' (size-based),
    or 'TRAIN/VAL/TEST' e.g. '0.7/0.15/0.15'.
    test_csv / test_last: a FIXED test split instead of a hashed one —
    `test_csv` is a second CSV (same columns) whose rows are the test split;
    `test_last` makes the LAST rows of this CSV the test split, as a row count
    (`300`) or a fraction of the file (`0.3`). Every other row is training
    data, divided train/val by `split`'s train:val ratio (ATOM always needs a
    validation split to select the model; its test ratio is ignored).
    modality: declared input type (ADR-0008) — 'tabular' (default), 'text', or
    'timeseries'. Recorded in the manifest; drives which methods a run uses.
    source: optional provenance dict recorded under dataset.source (e.g. how a
    timeseries CSV was feature-extracted into this tabular package)."""
    if modality not in TABULAR_MODALITIES:
        raise ValueError(
            f"--type must be one of {', '.join(TABULAR_MODALITIES)} for a CSV "
            f"(images use 'atom pack-images'), got {modality!r}")
    import pyarrow as pa
    import pyarrow.parquet as pq

    csv_path = Path(csv_path)
    name = name or csv_path.stem
    root = Path(out_dir) / name
    for sub in ("raw", "processed", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    raw_dest = root / "raw" / csv_path.name
    shutil.copyfile(csv_path, raw_dest)

    with open_text_tolerant(csv_path) as fh:
        reader = csv.reader(fh)
        header = next(reader)
        columns = _dedupe(header)
        if target is not None and target not in columns:
            raise ValueError(f"target column {target!r} not in CSV header")
        all_columns = columns + [id_column]
        # materialize so 'auto' can size the split; blank lines are not rows
        records = [r for r in reader if r]

    # (source file name, row index in that file, record) for every sample, and
    # the position from which samples are the FIXED test split (None = hashed).
    samples = [(csv_path.name, i, r) for i, r in enumerate(records)]
    test_from, test_origin, test_raw = None, None, None
    if test_csv is not None and test_last is not None:
        raise ValueError("--test and --test-last are alternatives: give one of them")
    if test_csv is not None:
        test_path = Path(test_csv)
        if test_path.name == csv_path.name:
            raise ValueError(
                "--test file must have a different file name than the training CSV")
        test_records = _read_test_csv(test_path, columns)
        test_from, test_origin = len(samples), {"file": test_path.name}
        samples += [(test_path.name, i, r) for i, r in enumerate(test_records)]
        test_raw = root / "raw" / test_path.name
        shutil.copyfile(test_path, test_raw)
    elif test_last is not None:
        n_test = _resolve_test_last(test_last, len(samples))
        test_from, test_origin = len(samples) - n_test, {"last_rows": n_test}
    if test_from is not None and not 0 < test_from < len(samples):
        raise ValueError("--test/--test-last must leave both training rows and test rows")

    ratios, split_mode = resolve_split(split, len(samples))
    if test_from is not None:
        # train:val keeps the requested proportion; nothing hashes into test
        p_train = ratios["train"] / (ratios["train"] + ratios["val"])
        hash_ratios = {"train": p_train, "val": 1.0 - p_train, "test": 0.0}
        split_mode += "+fixed-test"
    else:
        hash_ratios = ratios
    buckets = {s: {c: [] for c in all_columns} for s in ratios}
    counts = {s: 0 for s in ratios}
    label_counts: dict[str, int] = {}
    tgt_idx = columns.index(target) if target is not None else -1
    for pos, (src_name, idx, record) in enumerate(samples):
        sid = f"{src_name}#{idx}"
        if test_from is None:
            sp = _hash_split(sid, ratios)
        elif pos >= test_from:
            sp = "test"  # fixed: by position, never by hash
        else:
            sp = "train" if _hash_split(sid, hash_ratios) == "train" else "val"
        counts[sp] += 1
        bucket = buckets[sp]
        for i, col in enumerate(columns):
            bucket[col].append(record[i] if i < len(record) else "")
        bucket[id_column].append(sid)
        if target is not None:
            v = (record[tgt_idx] if tgt_idx < len(record) else "").strip()
            label_counts[v] = label_counts.get(v, 0) + 1

    # typed schema from ALL values of each column (ADR-0003: processed is typed)
    types = {}
    for col in columns:
        types[col] = (pa.string() if col == target else _infer_arrow_type(
            v for bucket in buckets.values() for v in bucket[col]))
    types[id_column] = pa.string()

    def _array(col: str, values: list[str]):
        t = types[col]
        if t == pa.string():
            return pa.array(values, type=t)
        cast = []
        for v in values:
            v = v.strip()
            try:
                cast.append(int(v) if t == pa.int64() else float(v))
            except ValueError:
                cast.append(None)
        return pa.array(cast, type=t)

    schema = pa.schema([(c, types[c]) for c in all_columns])
    checksums = {}
    for split_name, data in buckets.items():  # (not `split`: that is the ratio argument)
        table = pa.table({c: _array(c, data[c]) for c in all_columns}, schema=schema)
        dest = root / "processed" / f"{split_name}.parquet"
        pq.write_table(table, dest, compression="snappy")
        checksums[f"processed/{split_name}.parquet"] = _sha256_file(dest)
    checksums[f"raw/{csv_path.name}"] = _sha256_file(raw_dest)
    if test_raw is not None:
        checksums[f"raw/{test_raw.name}"] = _sha256_file(test_raw)

    total = sum(counts.values())
    split_method = "hash" if test_from is None else "fixed-test+hash"
    split_ratios = ({k: round(v, 6) for k, v in ratios.items()} if test_from is None
                    else {k: round(counts[k] / total, 6) for k in ratios})  # as realized
    split_doc = {
        "version": "split_v1",
        "method": split_method,
        "mode": split_mode,
        "seed": SPLIT_SEED,
        "ratios": split_ratios,
        **({"test": test_origin} if test_origin else {}),
        "id_scheme": "<raw file name>#<0-based row index>",
        "counts": {**counts, "total": sum(counts.values())},
        "ids_included": False,
    }
    (root / "splits" / "split_v1.json").write_text(json.dumps(split_doc, indent=2))

    manifest = {
        "manifest_version": "atom-dataset-v1",
        "dataset": {
            "name": name,
            "modality": modality,
            **({"source": source} if source else {}),
            "dataset_type": "supervised" if target else "unlabeled",
        },
        "counts": {"files": 2 if test_raw is not None else 1,
                   "samples": split_doc["counts"]},
        "schema": {
            "mode": "tabular",
            "id_column": id_column,
            "columns": [{"name": c, "stored_type": str(types[c])} for c in all_columns],
        },
        "roles": {
            "id": id_column,
            "target": [target] if target else [],
            "ignore": [],
            "group": None,
            "time": None,
        },
        "labels": (
            [{"column": target, "classes": dict(sorted(label_counts.items()))}] if target else []
        ),
        "split": {"method": split_method, "mode": split_mode, "seed": SPLIT_SEED,
                  "ratios": split_ratios,
                  **({"test": test_origin} if test_origin else {}),
                  "file": "splits/split_v1.json"},
        "files": [
            {
                "name": f.name,
                "path": f"raw/{f.name}",
                "size_bytes": f.stat().st_size,
                "sha256": checksums[f"raw/{f.name}"],
                "detected_type": "csv",
                "role": "data",
            }
            for f in ([raw_dest] + ([test_raw] if test_raw is not None else []))
        ],
        "checksums": checksums,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    (root / "README.md").write_text(
        f"# {name} — ATOM Dataset Package\n\nGenerated by `atom pack` from "
        f"`{csv_path.name}`. See manifest.json for schema, roles, and checksums.\n"
    )
    return root


_TS_STATS = ("mean", "std", "min", "max", "last", "slope")


def _summarize(values: list[float]) -> list[float]:
    """Per-sequence summary stats over one ordered numeric channel."""
    import math

    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return [float("nan")] * len(_TS_STATS)
    n = len(vals)
    mean = sum(vals) / n
    std = (sum((v - mean) ** 2 for v in vals) / n) ** 0.5 if n > 1 else 0.0
    if n > 1:  # linear-trend slope over the ordered index
        mx = (n - 1) / 2
        den = sum((i - mx) ** 2 for i in range(n))
        slope = sum((i - mx) * (v - mean) for i, v in enumerate(vals)) / den if den else 0.0
    else:
        slope = 0.0
    return [mean, std, min(vals), max(vals), vals[-1], slope]


def pack_timeseries_csv(
    csv_path: str | Path,
    out_dir: str | Path,
    name: str | None = None,
    target: str | None = None,
    time_col: str | None = None,
    group_col: str | None = None,
    split: str | None = None,
    layout: str = "features",
    max_len: int = 512,
) -> Path:
    """Time-series CSV -> tabular ADP (ADR-0008 Phase 2). Rows are grouped by
    `group_col` (one sequence per group) and ordered by `time_col`; the label is
    the group's last value. Two layouts:

    - **features** (default, torch-free): summarize each numeric channel per
      sequence (mean/std/min/max/last/slope) -> the existing classifiers run on
      any machine.
    - **raw**: keep the ordered values, channel-major, padded/truncated to a
      fixed length L (columns `<ch>__t<k>`). Recorded shape (n_channels, L) lets
      the deep sequence models (conv1d/lstm) reshape X -> (n, C, L); the tabular
      classifiers also run on it (the "wide sequence" view).

    The split is per-sequence, so no group leaks across train/val/test."""
    from collections import OrderedDict

    from atom.core.ingest.profiler import parse_numeric

    if layout not in ("features", "raw"):
        raise ValueError(f"--ts-layout must be 'features' or 'raw', got {layout!r}")
    csv_path = Path(csv_path)
    name = name or csv_path.stem
    if not (time_col and group_col and target):
        raise ValueError("--type timeseries needs --time, --group and --target")

    with open_text_tolerant(csv_path) as fh:
        reader = csv.reader(fh)
        header = _dedupe(next(reader))
        for col in (time_col, group_col, target):
            if col not in header:
                raise ValueError(f"column {col!r} not in CSV header")
        idx = {c: i for i, c in enumerate(header)}
        rows = [rec for rec in reader]

    feat_cols = [c for c in header if c not in (time_col, group_col, target)]
    probe = rows[:500] or rows
    numeric_feats = [
        c for c in feat_cols
        if probe and sum(parse_numeric(r[idx[c]] if idx[c] < len(r) else "") is not None
                         for r in probe) >= 0.8 * len(probe)
    ]
    if not numeric_feats:
        raise ValueError("no numeric feature columns for the time series")

    groups: OrderedDict[str, list] = OrderedDict()
    for r in rows:
        groups.setdefault(r[idx[group_col]] if idx[group_col] < len(r) else "", []).append(r)

    def _tkey(rec):
        v = parse_numeric(rec[idx[time_col]] if idx[time_col] < len(rec) else "")
        return (0, v) if v is not None else (1, rec[idx[time_col]] if idx[time_col] < len(rec) else "")

    ordered = [(sorted(g, key=_tkey)) for g in groups.values()]

    def _chan(seq, c):
        return [parse_numeric(r[idx[c]] if idx[c] < len(r) else "") for r in seq]

    if layout == "features":
        out_header = [f"{c}__{s}" for c in numeric_feats for s in _TS_STATS] + [target]
        out_rows = [
            [x for c in numeric_feats for x in _summarize(_chan(seq, c))]
            + [seq[-1][idx[target]] if idx[target] < len(seq[-1]) else ""]
            for seq in ordered
        ]
        src = {"modality": "timeseries", "layout": "features", "time": time_col,
               "group": group_col, "stats": list(_TS_STATS), "n_sequences": len(ordered)}
    else:  # raw: fixed-length channel-major flatten
        L = min(max(len(seq) for seq in ordered), max_len)
        out_header = [f"{c}__t{k}" for c in numeric_feats for k in range(L)] + [target]
        out_rows = []
        for seq in ordered:
            flat: list = []
            for c in numeric_feats:
                vals = [v if v is not None else 0.0 for v in _chan(seq, c)][:L]
                vals += [0.0] * (L - len(vals))  # right-pad
                flat += vals
            flat.append(seq[-1][idx[target]] if idx[target] < len(seq[-1]) else "")
            out_rows.append(flat)
        src = {"modality": "timeseries", "layout": "raw", "time": time_col,
               "group": group_col, "n_channels": len(numeric_feats), "seq_len": L,
               "channels": numeric_feats, "n_sequences": len(ordered)}

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp_csv = Path(td) / f"{name}_ts.csv"
        with tmp_csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(out_header)
            w.writerows(out_rows)
        return pack_csv(tmp_csv, out_dir, name=name, target=target, split=split,
                        modality="tabular", source=src)
