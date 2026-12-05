"""Provenance out: every run leaves a self-describing record — including runs
that fail part-way (AMP export lives in amp.py; this is provenance/ + native/)."""

from __future__ import annotations

import json
import pickle
import platform
import sys
import time
from pathlib import Path
from typing import Any


class RunWriter:
    """Created BEFORE the search so a run that fails or is killed still leaves
    its record: run.json carries a `status` (running -> complete | failed) and
    trials.jsonl is appended and flushed as each trial finishes."""

    def __init__(self, out_root: str | Path, run_name: str):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = Path(out_root) / f"{run_name}-{stamp}"
        Path(out_root).mkdir(parents=True, exist_ok=True)
        self.dir, n = base, 2
        while True:  # two runs in the same second must not share a directory
            try:
                self.dir.mkdir(exist_ok=False)
                break
            except FileExistsError:
                self.dir = base.with_name(f"{base.name}-{n}")
                n += 1
        (self.dir / "provenance").mkdir()
        (self.dir / "native").mkdir()
        self._trials = (self.dir / "provenance" / "trials.jsonl").open("w")
        self._run_doc: dict[str, Any] = {}

    def write_run(self, doc: dict[str, Any], status: str = "complete") -> None:
        self._run_doc = {**doc, "status": status, "environment": _environment()}
        self._flush_run()

    def write_status(self, status: str, error: str = "") -> None:
        """Update run.json's status in place (e.g. 'failed' + the reason)."""
        self._run_doc = {**self._run_doc, "status": status}
        if error:
            self._run_doc["error"] = error
        self._flush_run()

    def _flush_run(self) -> None:
        (self.dir / "provenance" / "run.json").write_text(
            json.dumps(self._run_doc, indent=2, default=str))

    def append_trial(self, trial_doc: dict[str, Any]) -> None:
        self._trials.write(json.dumps(trial_doc, default=str) + "\n")
        self._trials.flush()

    def write_metrics(self, doc: dict[str, Any]) -> None:
        (self.dir / "metrics.json").write_text(json.dumps(doc, indent=2, default=str))

    def write_model(self, payload: Any) -> Path:
        path = self.dir / "native" / "model.pkl"
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        return path

    def close(self) -> None:
        if not self._trials.closed:
            self._trials.close()


def _environment() -> dict[str, str]:
    import numpy
    import pyarrow
    import sklearn

    import atom

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "atom": atom.__version__,
        "numpy": numpy.__version__,
        "pyarrow": pyarrow.__version__,
        "scikit-learn": sklearn.__version__,
    }
