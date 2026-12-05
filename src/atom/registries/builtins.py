"""Load ATOM's built-in stable module set (idempotent — import side effects)."""


def load_builtins() -> None:
    from atom.registries.methods import (  # noqa: F401
        sklearn_supervised,
        sklearn_unsupervised,
        torch_deep,
    )
    from atom.registries.metrics import basic  # noqa: F401
    from atom.registries.preprocessing import simple  # noqa: F401
