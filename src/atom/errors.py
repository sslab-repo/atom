"""User-facing errors.

`AtomError` is raised when a run cannot proceed for a reason the caller can
act on (bad target, unsupported modality, no successful trials, …). It is a
normal `Exception`, so library callers can catch it; the CLI turns it into a
one-line message and exit status 1.
"""

from __future__ import annotations


class AtomError(RuntimeError):
    """A run cannot proceed; the message says why and what to change."""
